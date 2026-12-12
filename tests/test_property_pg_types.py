"""Postgres-only types, generated values, SQLAlchemy Core as the oracle.

`test_property_hydration.py` generates values for the types every backend has,
on sqlite. The types only postgres has are decoded by its drivers, each its own
way: asyncpg hands back `Range`s, `Record`s and `timedelta`s itself, psycopg
through its adapters, and SQLAlchemy's processors sit on top of both. Nothing
else holds rowform to Core over them.

Each example writes one row through Core and the same row through rowform, then
reads both through each: rowform's bind processors must write what Core's write,
and its hydrator must read what Core's `Row` reads, in value and in type. The
read is a whole entity or a generated projection, which includes element access
(an ARRAY index and slice, a JSONB key), where the result type is not the
column's.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import decimal
import enum
import math
from typing import Any

import pytest
import sqlalchemy as sa
from conftest import create_all, drop_all, engine_at, examples, pg_url
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy.dialects import postgresql as pg
from sqlalchemy.orm import Mapped

import rowform as rf


class Shade(enum.Enum):
    DIM = "dim"
    BRIGHT = "bright"


class Lowered(sa.types.TypeDecorator):
    """Processing on both sides, each visible: a skipped bind processor stores the
    original case, and a skipped result processor reads back without the brackets.
    The result side must not undo the bind side, or the write oracle cannot tell."""

    impl = sa.String
    cache_ok = True

    def process_bind_param(self, value, dialect):
        return None if value is None else value.lower()

    def process_result_value(self, value, dialect):
        return None if value is None else f"<{value}>"


class Base(rf.Base):
    metadata = sa.MetaData()


class PgSample(Base):
    __tablename__ = "prop_pg_sample"

    id: Mapped[int] = rf.mapped_column(primary_key=True)
    ints: Mapped[list] = rf.mapped_column(pg.ARRAY(sa.Integer))
    texts: Mapped[list | None] = rf.mapped_column(pg.ARRAY(sa.Text))
    amounts: Mapped[list] = rf.mapped_column(pg.ARRAY(sa.Numeric(12, 3)))
    uids: Mapped[list] = rf.mapped_column(pg.ARRAY(sa.Uuid))
    shades: Mapped[list] = rf.mapped_column(
        pg.ARRAY(sa.Enum(Shade, name="prop_pg_shade"))
    )
    doc: Mapped[Any] = rf.mapped_column(pg.JSONB)
    plain_doc: Mapped[Any] = rf.mapped_column(sa.JSON)
    span: Mapped[dt.timedelta] = rf.mapped_column(sa.Interval)
    at: Mapped[dt.datetime] = rf.mapped_column(sa.DateTime(timezone=True))
    big: Mapped[int] = rf.mapped_column(sa.BigInteger)
    ratio: Mapped[float] = rf.mapped_column(sa.Double)
    exact: Mapped[decimal.Decimal] = rf.mapped_column(sa.Numeric(30, 10))
    address: Mapped[str] = rf.mapped_column(pg.INET)
    window: Mapped[Any] = rf.mapped_column(pg.INT4RANGE)
    tags: Mapped[dict] = rf.mapped_column(pg.HSTORE)
    lowered: Mapped[str | None] = rf.mapped_column(Lowered)


T = PgSample.__table__

# Neither postgres TEXT nor JSONB takes a NUL; no surrogates either.
TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    max_size=12,
)
INT32 = st.integers(min_value=-(2**31), max_value=2**31 - 1)
JSON = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**53), max_value=2**53)
    | st.floats(allow_nan=False, allow_infinity=False)
    | TEXT,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(TEXT, inner, max_size=3),
    max_leaves=8,
)


@st.composite
def ranges(draw) -> pg.Range:
    if draw(st.integers(0, 7)) == 0:
        return pg.Range(empty=True)
    # One short of int4 at each end: a closed bound is stored canonically, as `[)`.
    bound = st.integers(min_value=-(2**31) + 1, max_value=2**31 - 2)
    lower, upper = sorted(draw(st.lists(bound, min_size=2, max_size=2)))
    return pg.Range(
        draw(st.none() | st.just(lower)),
        draw(st.none() | st.just(upper)),
        bounds=draw(st.sampled_from(["[)", "[]", "(]", "()"])),
    )


ZONES = st.sampled_from(
    [dt.UTC, dt.timezone(dt.timedelta(hours=5, minutes=30)), dt.timezone(dt.timedelta(hours=-8))]
)

VALUES: dict[str, st.SearchStrategy[Any]] = {
    "ints": st.lists(st.none() | INT32, max_size=5),
    "texts": st.none() | st.lists(st.none() | TEXT, max_size=4),
    "amounts": st.lists(
        st.decimals(min_value=-(10**8), max_value=10**8, places=3, allow_nan=False),
        max_size=4,
    ),
    "uids": st.lists(st.uuids(), max_size=3),
    "shades": st.lists(st.sampled_from(Shade), max_size=3),
    "doc": JSON,
    "plain_doc": JSON,
    "span": st.timedeltas(min_value=-dt.timedelta(days=10**6), max_value=dt.timedelta(days=10**6)),
    "at": st.datetimes(
        min_value=dt.datetime(1900, 1, 1), max_value=dt.datetime(2200, 1, 1), timezones=ZONES
    ),
    "big": st.integers(min_value=-(2**63), max_value=2**63 - 1),
    "ratio": st.floats(),
    "exact": st.decimals(
        min_value=-(10**19), max_value=10**19, places=10, allow_nan=False, allow_infinity=False
    ),
    "address": st.ip_addresses().map(str),
    "window": ranges(),
    "tags": st.dictionaries(TEXT, st.none() | TEXT, max_size=3),
    "lowered": st.none() | TEXT,
}
rows = st.fixed_dictionaries(VALUES)

#: What a projection may select: every column, and expressions whose result type
#: is not their column's.
EXPRESSIONS: dict[str, Any] = {name: T.c[name] for name in VALUES} | {
    "ints[1]": T.c.ints[1],
    "ints[1:2]": T.c.ints[1:2],
    "cardinality(ints)": sa.func.cardinality(T.c.ints),
    "amounts[1]": T.c.amounts[1],
    "doc['k']": T.c.doc["k"],
    "doc['k'].astext": T.c.doc["k"].astext,
    "lower(window)": sa.func.lower(T.c.window),
    "tags['k']": T.c.tags["k"],
    "at::date": sa.cast(T.c.at, sa.Date),
    "span + span": T.c.span + T.c.span,
}
projections = st.lists(st.sampled_from(sorted(EXPRESSIONS)), min_size=1, max_size=6, unique=True)


def same(got: Any, expected: Any) -> bool:
    """Equal in value and in type, at every level; NaN equals NaN."""
    if type(got) is not type(expected):
        return False
    if isinstance(got, float) and math.isnan(got):
        return math.isnan(expected)
    if isinstance(got, list | tuple):
        return len(got) == len(expected) and all(map(same, got, expected))
    if isinstance(got, dict):
        return got.keys() == expected.keys() and all(same(got[k], expected[k]) for k in got)
    return got == expected


def assert_same(got: Any, expected: Any, what: str) -> None:
    assert same(got, expected), f"{what}: {got!r} ({type(got)}) != {expected!r} ({type(expected)})"


async def _write_both(db: rf.Engine, values: dict[str, Any]) -> None:
    """Row 1 through Core, row 2 through rowform."""
    async with db.sa_engine.begin() as conn:
        await conn.execute(sa.delete(T))
        await conn.execute(sa.insert(T).values(id=1, **values))
    await db.execute(sa.insert(T).values(id=2, **values))


async def _core(db: rf.Engine, statement: Any) -> list[tuple[Any, ...]]:
    async with db.sa_engine.connect() as conn:
        return [tuple(row) for row in await conn.execute(statement)]


@pytest.fixture(params=["asyncpg", "psycopg"])
def url(request):
    url = pg_url(request.getfixturevalue("pg_dsn"), request.param)

    async def table(create: bool) -> None:
        async with engine_at(url) as db:
            async with db.sa_engine.begin() as conn:
                await conn.execute(sa.text("CREATE EXTENSION IF NOT EXISTS hstore"))
            await drop_all(db, Base.metadata)
            if create:
                await create_all(db, Base.metadata)

    asyncio.run(table(create=True))
    yield url
    asyncio.run(table(create=False))


SETTINGS = settings(
    max_examples=examples(25),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


@SETTINGS
@given(values=rows)
def test_rowform_writes_what_core_writes(url, values):
    """Both rows, read by Core, are the same row."""

    async def go():
        async with engine_at(url) as db:
            await _write_both(db, values)
            return await _core(db, sa.select(T).order_by(T.c.id))

    by_core, by_rowform = asyncio.run(go())
    for column, theirs, ours in zip(T.columns, by_core, by_rowform, strict=True):
        if column.key != "id":
            assert_same(ours, theirs, column.key)


@SETTINGS
@given(values=rows)
def test_a_whole_entity_reads_what_core_reads(url, values):
    statement = sa.select(PgSample).order_by(PgSample.id)

    async def go():
        async with engine_at(url) as db:
            await _write_both(db, values)
            return await db.fetch_all(statement), await _core(db, statement)

    entities, core_rows = asyncio.run(go())
    assert len(entities) == len(core_rows) == 2
    for entity, core_row in zip(entities, core_rows, strict=True):
        assert isinstance(entity, PgSample)
        for column, expected in zip(T.columns, core_row, strict=True):
            assert_same(getattr(entity, column.key), expected, column.key)


@SETTINGS
@given(values=rows, names=projections)
def test_a_projection_reads_what_core_reads(url, values, names):
    """Through `fetch_all` and through `execute()`'s `Result`."""
    statement = sa.select(*(EXPRESSIONS[name] for name in names)).order_by(T.c.id)

    async def go():
        async with engine_at(url) as db:
            await _write_both(db, values)
            fetched = await db.fetch_all(statement)
            executed = [tuple(row) for row in await db.execute(statement)]
            return fetched, executed, await _core(db, statement)

    fetched, executed, core_rows = asyncio.run(go())
    if len(names) == 1:
        fetched = [(value,) for value in fetched]
    for ours in (fetched, executed):
        assert len(ours) == len(core_rows) == 2
        for row, core_row in zip(ours, core_rows, strict=True):
            for name, got, expected in zip(names, row, core_row, strict=True):
                assert_same(got, expected, name)
