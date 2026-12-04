"""A prepared INSERT/UPDATE sends the SQL Core sends for its parameters.

`prepare()` compiles once, before it knows the parameters or how the query will
run. Core compiles a write for the keys of its parameters and for one set or
many: given more keys, an UPDATE sets more columns; given fewer, an INSERT
leaves the rest to their defaults; run with many sets, an INSERT does not carry
the single execute's implicit `RETURNING <pk>`, which sqlite's executemany
refuses. A list of one set is a single execute, as in Core.
"""

from __future__ import annotations

from functools import partial

import pytest
import sqlalchemy as sa
from conftest import engine_at, pg_url, sqlite_url

SERIAL = sa.Table(
    "t_prepared_serial",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String),
    sa.Column("status", sa.String, server_default="new"),
    sa.Column("size", sa.Integer, default=7),
)
#: A key the database computes: a single execute reads it back with RETURNING on
#: every dialect, sqlite included.
COMPUTED = sa.Table(
    "t_prepared_computed",
    sa.MetaData(),
    sa.Column(
        "id",
        sa.Integer,
        primary_key=True,
        default=sa.text("(SELECT coalesce(max(id), 0) + 1 FROM t_prepared_computed)"),
    ),
    sa.Column("name", sa.String),
)
TABLES = (SERIAL, COMPUTED)
ONE = {"name": "a"}
MANY = [{"name": "b"}, {"name": "c"}]

BY_KEY = SERIAL.c.id == sa.bindparam("key")
#: `(statement, one set, many sets)`.
STATEMENTS = {
    "insert": (sa.insert(SERIAL), ONE, MANY),
    "insert-serial": (sa.insert(SERIAL).values(name=sa.bindparam("name")), ONE, MANY),
    "insert-computed": (sa.insert(COMPUTED).values(name=sa.bindparam("name")), ONE, MANY),
    "update": (
        sa.update(SERIAL).where(BY_KEY),
        {"key": 1, "name": "x"},
        [{"key": 1, "name": "y"}, {"key": 2, "name": "z"}],
    ),
    "update-values": (
        sa.update(SERIAL).where(BY_KEY).values(name=sa.bindparam("to")),
        {"key": 1, "to": "x"},
        [{"key": 1, "to": "y"}, {"key": 2, "to": "z"}],
    ),
    # A key beside `.values()` is one more column to set, as in Core.
    "update-values-and-a-column": (
        sa.update(SERIAL).where(BY_KEY).values(name=sa.bindparam("to")),
        {"key": 1, "to": "x", "status": "s"},
        [{"key": 1, "to": "y", "status": "t"}, {"key": 2, "to": "z", "status": "u"}],
    ),
}


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request) -> str:
    if request.param == "sqlite":
        return sqlite_url(request.getfixturevalue("sqlite_path"))
    return pg_url(request.getfixturevalue("pg_dsn"), request.param)


@pytest.fixture
async def db(url):
    async with engine_at(url) as db:
        for table in TABLES:
            await db.drop_all(table.metadata)
            await db.create_all(table.metadata)
        # Keys 1 and 2, for the UPDATE.
        await db.execute(sa.insert(SERIAL), [{"name": "p"}, {"name": "q"}])
        # prepare() compiles for what the engine has learned about the server.
        await db.fetch_all(sa.select(sa.literal(1)))
        yield db
        for table in TABLES:
            await db.drop_all(table.metadata)


async def _core(db, statement, parameters):
    """`(rows, the SQL sent)` through Core, rolled back."""
    seen: list[str] = []

    def record(conn, cursor, sql, params, context, executemany):
        seen.append(sql)

    sync = db.sa_engine.sync_engine
    sa.event.listen(sync, "before_cursor_execute", record)
    try:
        async with db.sa_engine.connect() as conn:
            result = await conn.execute(statement, parameters)
            rows = [tuple(row) for row in result] if result.returns_rows else None
            await conn.rollback()
    finally:
        sa.event.remove(sync, "before_cursor_execute", record)
    return rows, seen


async def _ours(db, run):
    """`(what run returned, the SQL sent)` through rowform."""
    seen: list[str] = []
    db.observer = lambda sql, seconds, rows, cache: seen.append(sql)
    try:
        returned = await run()
    finally:
        db.observer = None
    return returned, seen


@pytest.mark.parametrize("name", STATEMENTS)
@pytest.mark.parametrize("first", ["one", "many"], ids=["one-first", "many-first"])
class TestTheSqlIsCores:
    async def test_through_execute(self, db, name, first):
        """Either order on one prepared query: whichever ran first must not decide
        the other's SQL."""
        statement, one, many = STATEMENTS[name]
        query = db.prepare(statement)
        order = [one, many] if first == "one" else [many, one]
        for parameters in order:
            _, expected = await _core(db, statement, parameters)
            _, sent = await _ours(db, partial(db.execute, query, parameters))
            assert sent == expected

    async def test_through_execute_many(self, db, name, first):
        statement, one, many = STATEMENTS[name]
        query = db.prepare(statement)
        runs = [partial(db.execute, query, one), partial(db.execute_many, query, many)]
        expectations = [one, many]
        if first == "many":
            runs.reverse()
            expectations.reverse()
        for run, parameters in zip(runs, expectations, strict=True):
            _, expected = await _core(db, statement, parameters)
            _, sent = await _ours(db, run)
            assert sent == expected


@pytest.mark.parametrize("name", STATEMENTS)
class TestAListOfOneSet:
    async def test_is_a_single_execute(self, db, name):
        """As in Core: it keeps the single execute's RETURNING."""
        statement, one, _ = STATEMENTS[name]
        _, expected = await _core(db, statement, [one])
        _, sent = await _ours(db, lambda: db.execute(db.prepare(statement), [one]))
        assert sent == expected


class TestTheCompiles:
    def test_are_kept_with_the_prepared_query(self, db):
        """Each built on first use, then reused: a prepared write is compiled once
        per parameter key set and way it runs, as a bare statement is cached."""
        query = db.prepare(sa.insert(SERIAL))
        one = query._variant(("name",), False)
        assert one is not query
        assert query._variant(("name",), False) is one
        assert query._variant(("name",), True) not in (query, one)
        assert query._variant(("name", "size"), False) not in (query, one)
        assert query._variant(None, False) is query

    async def test_a_select_has_none(self, db):
        """A read compiles the same whatever its parameters, so it builds nothing."""
        query = db.prepare(sa.select(SERIAL.c.name).where(BY_KEY))
        assert await db.fetch_all(query, key=1) == ["p"]
        assert query._variants is None


def _rows(table):
    return sa.select(table.c.id, table.c.name, table.c.status, table.c.size).order_by(table.c.id)


class TestTheRowsAreWritten:
    async def test_an_omitted_column_gets_its_default(self, db):
        """The generated key, the server's default and the Python-side one, as
        through Core: none of them is sent as NULL or demanded of the caller."""
        query = db.prepare(sa.insert(SERIAL))
        await db.execute(query, ONE)
        await db.execute(query, MANY)
        await db.execute_many(query, [{"name": "d", "size": 1}, {"name": "e", "size": 2}])
        assert (await db.execute(_rows(SERIAL))).all()[2:] == [
            (3, "a", "new", 7),
            (4, "b", "new", 7),
            (5, "c", "new", 7),
            (6, "d", "new", 1),
            (7, "e", "new", 2),
        ]

    async def test_an_update_sets_only_the_columns_given(self, db):
        query = db.prepare(sa.update(SERIAL).where(BY_KEY))
        await db.execute(query, {"key": 1, "name": "x"})
        await db.execute(query, [{"key": 1, "status": "s"}, {"key": 2, "status": "t"}])
        await db.execute(query, {"key": 2, "size": 3})
        assert (await db.execute(_rows(SERIAL))).all() == [(1, "x", "s", 7), (2, "q", "t", 3)]

    async def test_a_column_beside_values_is_set(self, db):
        query = db.prepare(sa.update(SERIAL).where(BY_KEY).values(name=sa.bindparam("to")))
        await db.execute(query, {"key": 1, "to": "x", "status": "s"})
        assert (await db.execute(_rows(SERIAL))).all()[0] == (1, "x", "s", 7)

    async def test_a_computed_key(self, db):
        """sqlite's driver refuses an executemany of a statement that returns rows."""
        query = db.prepare(sa.insert(COMPUTED).values(name=sa.bindparam("name")))
        await db.execute(query, MANY)
        await db.execute_many(query, MANY)
        assert await db.fetch_all(sa.select(COMPUTED.c.id).order_by(COMPUTED.c.id)) == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "statement",
    [
        sa.insert(SERIAL).values(name=sa.bindparam("name")).returning(SERIAL.c.name),
        sa.insert(COMPUTED)
        .values(name=sa.bindparam("name"))
        .returning(COMPUTED.c.id, COMPUTED.c.name, sort_by_parameter_order=True),
    ],
    ids=["serial", "computed-in-parameter-order"],
)
class TestAnExplicitReturning:
    async def test_returns_cores_rows_with_cores_sql(self, db, statement):
        expected = await _core(db, statement, MANY)

        async def run():
            async with db.connect() as conn:
                rows = [tuple(row) for row in await conn.execute(db.prepare(statement), MANY)]
                await conn.rollback()
            return rows

        assert await _ours(db, run) == expected
