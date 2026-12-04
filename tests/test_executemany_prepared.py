"""A prepared query run with many parameter sets sends Core's executemany SQL.

`prepare()` compiles once, as a single execute, before it knows how the query
will run. Run with many sets, it must not carry the single execute's implicit
`RETURNING <pk>`, which sqlite's executemany refuses; a list of one set is a
single execute, as in Core.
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

#: `.values()` keeps the prepared INSERT to the columns given; a bare
#: `insert(table)` prepared without parameter keys lists every column.
STATEMENTS = {
    "insert-serial": (sa.insert(SERIAL).values(name=sa.bindparam("name")), ONE, MANY),
    "insert-computed": (sa.insert(COMPUTED).values(name=sa.bindparam("name")), ONE, MANY),
    "update": (
        sa.update(SERIAL).where(SERIAL.c.id == sa.bindparam("key")).values(name=sa.bindparam("to")),
        {"key": 1, "to": "x"},
        [{"key": 1, "to": "y"}, {"key": 2, "to": "z"}],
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


class TestTheExecutemanyCompile:
    def test_is_kept_with_the_prepared_query(self, db):
        """Compiled on first use, then reused: a prepared query is compiled once per way it runs."""
        query = db.prepare(sa.insert(COMPUTED).values(name=sa.bindparam("name")))
        many = query._as_executemany()
        assert many is not query
        assert query._as_executemany() is many
        assert many._as_executemany() is many


class TestTheRowsAreWritten:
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
