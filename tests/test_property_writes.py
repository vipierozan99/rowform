"""Generated writes, with SQLAlchemy Core as the oracle.

`tests/test_property_hydration.py` generates reads. The write path decides more
per execution than a read does: which columns the statement names follows from
the parameters' keys, one set compiles differently from many, a column left out
gets a default from one of four places, and a RETURNING over many sets is
rewritten into pages. Each of those was first tested with cases someone thought
of, and each had a bug in a case nobody did.

So here the *execution* is generated: the statement, the keys of every parameter
set, whether it is one set or many, RETURNING or not, prepared or not, on the
engine or in a scope. Core and rowform each run it against an empty copy of the
same table, and must send the same SQL, return the same rows and leave the same
rows behind, or both refuse.

All three drivers, because the differences are per driver: sqlite's executemany
refuses a statement that returns rows, and psycopg binds by name.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import enum
from typing import Any

import pytest
import sqlalchemy as sa
from conftest import engine_at, pg_url, sqlite_url
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import rowform as rf


class Shade(enum.Enum):
    DIM = "dim"
    BRIGHT = "bright"


def _shout(context: Any) -> str:
    """A default that reads the row it is filling in."""
    return f"{context.get_current_parameters().get('name')}!"


T = sa.Table(
    "prop_writes",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String),
    sa.Column("n", sa.Integer),
    # Two types whose bind processors do work, on sqlite and on postgres.
    sa.Column("at", sa.DateTime),
    sa.Column("shade", sa.Enum(Shade, name="prop_writes_shade")),
    sa.Column("scalar", sa.Integer, default=7),
    sa.Column("called", sa.Integer, default=lambda: 8),
    sa.Column("shouted", sa.String, default=_shout),
    sa.Column("served", sa.Integer, server_default="5"),
    sa.Column("stamp", sa.Integer, onupdate=9),
)

# No NUL (postgres and sqlite refuse it in TEXT) and no surrogates.
TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    max_size=8,
)
INTS = st.integers(min_value=-1000, max_value=1000)
VALUES: dict[str, st.SearchStrategy[Any]] = {
    "name": st.none() | TEXT,
    "n": st.none() | INTS,
    "at": st.none()
    | st.datetimes(min_value=dt.datetime(1990, 1, 1), max_value=dt.datetime(2100, 1, 1)),
    "shade": st.none() | st.sampled_from(Shade),
    "scalar": INTS,
    "called": INTS,
    "shouted": TEXT,
    "served": INTS,
    "stamp": INTS,
}
COLUMNS = sorted(VALUES)
#: What either side raises when it refuses an execution.
REFUSALS = (sa.exc.SQLAlchemyError, rf.RowformError)
SEEDED = [1, 2, 3]


def _keys(**kwargs: Any) -> st.SearchStrategy[list[str]]:
    return st.lists(st.sampled_from(COLUMNS), unique=True, **kwargs)


@st.composite
def executions(draw) -> dict[str, Any]:
    """One write and everything about how it is run."""
    kind = draw(st.sampled_from(["insert", "insert", "update", "delete"]))
    first = draw(_keys(max_size=5)) if kind != "delete" else []
    count = draw(st.sampled_from([1, 1, 2, 3, 5]))
    sets = []
    for index in range(count):
        keys = list(first)
        if index:
            # A later set may name columns the first did not, or lack one it had.
            keys += [key for key in draw(_keys(max_size=2)) if key not in keys]
            if keys and draw(st.integers(0, 9)) == 0:
                keys.remove(draw(st.sampled_from(keys)))
        each = {key: draw(VALUES[key]) for key in keys}
        if kind != "insert":
            each["which"] = draw(st.sampled_from(SEEDED))
        sets.append(each)
    literals = {}
    if kind != "delete":
        # Written into the statement, so they reach the SQL through the cache key.
        literals = {key: draw(VALUES[key]) for key in draw(_keys(max_size=2))}
    return {
        "kind": kind,
        "literals": literals,
        # One set is passed bare or as a list of one; Core treats them alike.
        "parameters": sets[0] if count == 1 and draw(st.booleans()) else sets,
        "returning": draw(st.none() | _keys(min_size=1, max_size=4)),
        "sorted": kind == "insert" and draw(st.booleans()),
        "prepared": draw(st.booleans()),
        "scoped": draw(st.booleans()),
    }


def _statement(execution: dict[str, Any]) -> Any:
    kind, literals = execution["kind"], execution["literals"]
    if kind == "insert":
        statement = sa.insert(T)
    elif kind == "update":
        statement = sa.update(T).where(T.c.id == sa.bindparam("which"))
    else:
        statement = sa.delete(T).where(T.c.id == sa.bindparam("which"))
    if literals:
        statement = statement.values(**literals)
    if execution["returning"]:
        options = {"sort_by_parameter_order": True} if execution["sorted"] else {}
        statement = statement.returning(T.c.id, *(T.c[key] for key in execution["returning"]), **options)
    return statement


async def _reset(db: Any, kind: str) -> None:
    """An empty table whose next generated key is 1, seeded for an UPDATE or DELETE."""
    async with db.sa_engine.begin() as conn:
        if db.dialect.name == "sqlite":
            await conn.execute(sa.delete(T))
        else:
            await conn.execute(sa.text(f"TRUNCATE {T.name} RESTART IDENTITY"))
        if kind != "insert":
            await conn.execute(sa.insert(T), [{"id": id, "name": f"seed{id}"} for id in SEEDED])


async def _left_behind(db: Any) -> list[tuple[Any, ...]]:
    async with db.sa_engine.connect() as conn:
        return [tuple(row) for row in await conn.execute(sa.select(T).order_by(T.c.id))]


def _rows(result: Any, execution: dict[str, Any]) -> Any:
    """What the execution returned. Rows come back in parameter order only when
    asked to, so otherwise they are compared as a set. Without a RETURNING of
    the statement's own there is nothing to compare: Core reads an implicit one
    into `inserted_primary_key`, which rowform does not have."""
    if not execution["returning"]:
        return None
    rows = [tuple(row) for row in result]
    return rows if execution["sorted"] else sorted(rows, key=repr)


async def _through_core(db: Any, execution: dict[str, Any]) -> dict[str, Any]:
    seen: list[str] = []

    def record(conn, cursor, sql, params, context, executemany):
        seen.append(sql)

    sync = db.sa_engine.sync_engine
    await _reset(db, execution["kind"])
    sa.event.listen(sync, "before_cursor_execute", record)
    outcome: dict[str, Any] = {"error": None, "rows": None}
    try:
        async with db.sa_engine.begin() as conn:
            result = await conn.execute(_statement(execution), execution["parameters"])
            outcome["rows"] = _rows(result, execution)
    except REFUSALS as error:
        outcome["error"] = error
    finally:
        sa.event.remove(sync, "before_cursor_execute", record)
    return outcome | {"sql": seen, "left": await _left_behind(db)}


async def _through_rowform(db: Any, execution: dict[str, Any]) -> dict[str, Any]:
    seen: list[str] = []
    await _reset(db, execution["kind"])
    statement = _statement(execution)
    outcome: dict[str, Any] = {"error": None, "rows": None}
    db.observer = lambda sql, seconds, rows, cache: seen.append(sql)
    try:
        if execution["prepared"]:
            statement = db.prepare(statement)
        if execution["scoped"]:
            async with db.begin() as conn:
                result = await conn.execute(statement, execution["parameters"])
        else:
            result = await db.execute(statement, execution["parameters"])
        outcome["rows"] = _rows(result, execution)
    except REFUSALS as error:
        outcome["error"] = error
    finally:
        db.observer = None
    return outcome | {"sql": seen, "left": await _left_behind(db)}


async def _both(url: str, execution: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    async with engine_at(url) as db:
        return await _through_core(db, execution), await _through_rowform(db, execution)


async def _table(url: str, create: bool) -> None:
    async with engine_at(url) as db:
        await db.drop_all(T.metadata)
        if create:
            await db.create_all(T.metadata)


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request):
    if request.param == "sqlite":
        url = sqlite_url(request.getfixturevalue("sqlite_path"))
    else:
        url = pg_url(request.getfixturevalue("pg_dsn"), request.param)
    asyncio.run(_table(url, create=True))
    yield url
    asyncio.run(_table(url, create=False))


# `url` makes the table once and every example empties it, so sharing it is safe.
@settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(execution=executions())
def test_a_write_matches_core(url, execution):
    """`asyncio.run` per example, as in the hydration properties: Hypothesis drives
    a synchronous callable."""
    core, ours = asyncio.run(_both(url, execution))

    # Refused by both or by neither. The message and class are rowform's own
    # where it refuses before the driver does, so only the refusal is compared.
    assert (ours["error"] is None) == (core["error"] is None), (
        f"core: {core['error']!r}\nrowform: {ours['error']!r}"
    )
    assert ours["left"] == core["left"]
    if core["error"] is None:
        assert ours["sql"] == core["sql"]
        assert ours["rows"] == core["rows"]
