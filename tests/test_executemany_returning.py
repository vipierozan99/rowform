"""`execute()` with many parameter sets and RETURNING gives the rows back.

Core runs such an INSERT as a few multi-row statements ("insertmanyvalues") and
returns every row; an UPDATE or DELETE it refuses. rowform used to run the
executemany and return nothing, so the rows were lost without a word.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import Author, begin, connect, create_all, drop_all, engine_at, pg_url, sqlite_url

ITEMS = sa.Table(
    "t_many_returning",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String),
    sa.Column("size", sa.Integer, default=7),
)
NAMES = [{"name": name} for name in "abcde"]


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request) -> str:
    if request.param == "sqlite":
        return sqlite_url(request.getfixturevalue("sqlite_path"))
    return pg_url(request.getfixturevalue("pg_dsn"), request.param)


@pytest.fixture
async def db(url):
    # Two rows a statement, so five sets take three round trips.
    async with engine_at(url, insertmanyvalues_page_size=2) as db:
        await drop_all(db, ITEMS.metadata)
        await create_all(db, ITEMS.metadata)
        yield db
        await drop_all(db, ITEMS.metadata)


async def _core(db, statement, parameters):
    """`(rows, the SQL sent)` through Core, rolled back."""
    seen: list[str] = []

    def record(conn, cursor, sql, params, context, executemany):
        seen.append(sql)

    sync = db.sa_engine.sync_engine
    sa.event.listen(sync, "before_cursor_execute", record)
    try:
        async with db.sa_engine.connect() as conn:
            rows = [tuple(row) for row in await conn.execute(statement, parameters)]
            await conn.rollback()
    finally:
        sa.event.remove(sync, "before_cursor_execute", record)
    return rows, seen


async def _ours(db, statement, parameters):
    """The same through rowform, in a scope that is rolled back."""
    seen: list[str] = []
    db.observer = lambda sql, seconds, rows, cache: seen.append(sql)
    try:
        async with connect(db) as conn:
            rows = [tuple(row) for row in await conn.execute(statement, parameters)]
            await conn.sa_connection.rollback()
    finally:
        db.observer = None
    return rows, seen


STATEMENTS = {
    "columns": sa.insert(ITEMS).returning(ITEMS.c.name, ITEMS.c.size),
    "in-parameter-order": sa.insert(ITEMS).returning(
        ITEMS.c.name, ITEMS.c.size, sort_by_parameter_order=True
    ),
    "a-literal-beside-the-parameters": sa.insert(ITEMS)
    .values(size=3)
    .returning(ITEMS.c.name, ITEMS.c.size, sort_by_parameter_order=True),
}


@pytest.mark.parametrize("name", STATEMENTS)
class TestAnInsert:
    async def test_returns_cores_rows_in_cores_round_trips(self, db, name):
        statement = STATEMENTS[name]
        expected, sent = await _core(db, statement, NAMES)
        rows, ours = await _ours(db, statement, NAMES)
        assert sorted(rows) == sorted(expected)
        assert len(rows) == 5
        assert ours == sent
        if statement._sort_by_parameter_order:
            assert rows == expected

    async def test_one_shot_is_committed(self, db, name):
        result = await db.execute(STATEMENTS[name], NAMES)
        assert len(result.all()) == 5
        assert await db.fetch_one(sa.select(sa.func.count()).select_from(ITEMS)) == 5


class TestKeysGivenOutOfOrder:
    async def test_rows_follow_the_parameters(self, db):
        statement = sa.insert(ITEMS).returning(ITEMS.c.id, sort_by_parameter_order=True)
        sets = [{"id": 50, "name": "x"}, {"id": 40, "name": "y"}, {"id": 45, "name": "z"}]
        assert (await db.execute(statement, sets)).all() == [(50,), (40,), (45,)]


class TestAListOfOneSet:
    async def test_is_a_single_execute_as_in_core(self, db):
        statement = sa.insert(ITEMS).returning(ITEMS.c.name)
        expected, sent = await _core(db, statement, [{"name": "a"}])
        rows, ours = await _ours(db, statement, [{"name": "a"}])
        assert (rows, ours) == (expected, sent)


class TestAnUpdateOrDelete:
    """No dialect here can return rows from an executemany of these; Core says so
    rather than run it and return nothing."""

    @pytest.mark.parametrize(
        "statement",
        [
            sa.update(ITEMS).where(ITEMS.c.name == sa.bindparam("n")).values(size=1).returning(ITEMS.c.id),
            sa.delete(ITEMS).where(ITEMS.c.name == sa.bindparam("n")).returning(ITEMS.c.id),
        ],
        ids=["update", "delete"],
    )
    async def test_is_refused_as_core_refuses_it(self, db, statement):
        sets = [{"n": "a"}, {"n": "b"}]
        with pytest.raises(sa.exc.StatementError, match="RETURNING when executemany"):
            await _core(db, statement, sets)
        with pytest.raises(sa.exc.StatementError, match="RETURNING when executemany"):
            await db.execute(statement, sets)

    async def test_without_returning_still_runs(self, db):
        await db.execute(sa.insert(ITEMS), NAMES)
        change = sa.update(ITEMS).where(ITEMS.c.name == sa.bindparam("n")).values(size=1)
        await db.execute(change, [{"n": "a"}, {"n": "b"}])
        assert await db.fetch_all(sa.select(ITEMS.c.size).order_by(ITEMS.c.name)) == [1, 1, 7, 7, 7]


class TestUnderASchemaMap:
    async def test_the_batches_are_translated(self, db):
        elsewhere = ITEMS.to_metadata(sa.MetaData(), schema="tenant")
        statement = sa.insert(elsewhere).returning(elsewhere.c.name)
        async with begin(db, schema_translate_map={"tenant": None}) as conn:
            rows = (await conn.execute(statement, NAMES)).all()
        assert sorted(rows) == [("a",), ("b",), ("c",), ("d",), ("e",)]


class TestReturningAModel:
    async def test_rows_are_hydrated(self, engine):
        """The sorting column SQLAlchemy adds to RETURNING is gone before the
        hydrator sees the rows."""
        statement = sa.insert(Author).returning(Author, sort_by_parameter_order=True)
        sets = [{"id": 90 - n, "name": f"n{n}", "active": True} for n in range(3)]
        authors = (await engine.execute(statement, sets)).scalars().all()
        assert [(a.id, a.name) for a in authors] == [(90, "n0"), (89, "n1"), (88, "n2")]
        assert all(isinstance(a, Author) for a in authors)


class TestThePageSize:
    """`insertmanyvalues_page_size` as an execution option, read where Core reads
    it: the connection's over the statement's, either over the engine's."""

    STATEMENT = sa.insert(ITEMS).returning(ITEMS.c.name)

    async def _both(self, db, statement, **scope):
        seen: list[str] = []
        db.observer = lambda sql, seconds, rows, cache: seen.append(sql)
        try:
            async with connect(db, **scope) as conn:
                await conn.execute(statement, NAMES)
                await conn.sa_connection.rollback()
        finally:
            db.observer = None
        sent: list[str] = []

        def record(conn, cursor, sql, params, context, executemany):
            sent.append(sql)

        sync = db.sa_engine.sync_engine
        sa.event.listen(sync, "before_cursor_execute", record)
        try:
            async with db.sa_engine.connect() as conn:
                await conn.execution_options(**scope)
                await conn.execute(statement, NAMES)
                await conn.rollback()
        finally:
            sa.event.remove(sync, "before_cursor_execute", record)
        return seen, sent

    async def test_on_the_statement(self, db):
        ours, cores = await self._both(
            db, self.STATEMENT.execution_options(insertmanyvalues_page_size=5)
        )
        assert ours == cores
        assert len(ours) == 1

    async def test_on_the_scope_over_the_statement(self, db):
        ours, cores = await self._both(
            db,
            self.STATEMENT.execution_options(insertmanyvalues_page_size=5),
            insertmanyvalues_page_size=1,
        )
        assert ours == cores
        assert len(ours) == 5
