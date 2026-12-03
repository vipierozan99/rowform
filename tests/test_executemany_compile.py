"""An executemany is compiled as one, as Core compiles it.

SQLAlchemy compiles an INSERT differently for many parameter sets: a single
execute asks for the generated primary key back (`RETURNING id`), an executemany
does not. rowform compiles statements itself, so it has to tell the compiler
which it is, and keep the two apart in its cache.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import engine_at, pg_url, sqlite_url

SERIAL = sa.Table(
    "t_many_serial",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String),
)
#: A primary key the database computes: a single execute reads it back with
#: RETURNING on every dialect, sqlite included.
COMPUTED = sa.Table(
    "t_many_computed",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True, default=sa.text("(SELECT coalesce(max(id), 0) + 1 FROM t_many_computed)")),
    sa.Column("name", sa.String),
)
ONE = {"name": "a"}
MANY = [{"name": "b"}, {"name": "c"}]


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request) -> str:
    if request.param == "sqlite":
        return sqlite_url(request.getfixturevalue("sqlite_path"))
    return pg_url(request.getfixturevalue("pg_dsn"), request.param)


@pytest.fixture
async def db(url):
    async with engine_at(url) as db:
        for table in (SERIAL, COMPUTED):
            await db.drop_all(table.metadata)
            await db.create_all(table.metadata)
        yield db
        for table in (SERIAL, COMPUTED):
            await db.drop_all(table.metadata)


async def _core_sql(db, statement, parameters) -> str:
    """The SQL Core sends for this execution, rolled back."""
    seen: list[str] = []

    def record(conn, cursor, sql, params, context, executemany):
        seen.append(sql)

    sync = db.sa_engine.sync_engine
    sa.event.listen(sync, "before_cursor_execute", record)
    try:
        async with db.sa_engine.connect() as conn:
            await conn.execute(statement, parameters)
            await conn.rollback()
    finally:
        sa.event.remove(sync, "before_cursor_execute", record)
    return seen[-1]


async def _our_sql(db, statement, parameters) -> str:
    seen: list[str] = []
    db.observer = lambda sql, seconds, rows, cache: seen.append(sql)
    try:
        await db.execute(statement, parameters)
    finally:
        db.observer = None
    return seen[-1]


@pytest.mark.parametrize("order", [(ONE, MANY), (MANY, ONE)], ids=["one-first", "many-first"])
class TestTheSqlIsCores:
    async def test_for_one_set_and_for_many(self, db, order):
        """Either order: whichever ran first must not decide the other's SQL."""
        statement = sa.insert(SERIAL)
        for parameters in order:
            expected = await _core_sql(db, statement, parameters)
            assert await _our_sql(db, statement, parameters) == expected

    async def test_a_computed_primary_key(self, db, order):
        """sqlite's driver refuses an executemany of a statement that returns rows,
        so the single execute's RETURNING must not reach it."""
        statement = sa.insert(COMPUTED)
        for parameters in order:
            await db.execute(statement, parameters)
        assert await db.fetch_all(sa.select(sa.func.count()).select_from(COMPUTED)) == [3]


class TestAListOfOneSet:
    async def test_is_compiled_as_the_executemany_it_runs_as(self, db):
        """Core runs a list of one as a single execute. rowform hands every list
        to the driver's executemany, so it compiles for that."""
        await db.execute(sa.insert(COMPUTED), [ONE])
        assert await db.fetch_all(sa.select(COMPUTED.c.name)) == ["a"]


class TestASingleExecute:
    async def test_does_not_leave_the_generated_key_unread(self, db):
        """Compiled for one set, the INSERT returns its key. rowform has no
        `inserted_primary_key` to put it in, but must still read past it."""
        result = await db.execute(sa.insert(COMPUTED), ONE)
        assert result.rowcount == 1
        assert await db.fetch_all(sa.select(COMPUTED.c.id)) == [1]
