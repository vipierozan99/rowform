"""rowform's statements are prepared where Core's are and recover as Core's do,
since Core runs them: on asyncpg in SQLAlchemy's per-connection adapter cache, so
the dialect's own settings reach rowform; on psycopg, in psycopg's.
`tests/test_migrations.py` holds every shape of a migration to Core.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import Author, begin, engine_at, pg_url, seeded
from sqlalchemy.ext.asyncio import create_async_engine

#: A table of its own, so a type change leaves the shared fixtures alone.
RETYPED = sa.table("t_retyped", sa.column("id"), sa.column("v"))
READ = sa.select(RETYPED.c.id, RETYPED.c.v).order_by(RETYPED.c.id)


@pytest.fixture(params=["asyncpg", "psycopg"])
def pg_driver(request):
    return request.param


@pytest.fixture
async def retyped(pg_dsn, pg_driver):
    """`(rf.Engine, migrate)`: a warm engine over `t_retyped`, and the migration that
    changes `v` from integer to bigint from another connection.
    """
    url = pg_url(pg_dsn, pg_driver)
    admin = create_async_engine(url)
    async with admin.begin() as conn:
        await conn.exec_driver_sql("DROP TABLE IF EXISTS t_retyped")
        await conn.exec_driver_sql("CREATE TABLE t_retyped (id integer, v integer)")
        await conn.exec_driver_sql("INSERT INTO t_retyped VALUES (1, 10)")

    async def migrate() -> None:
        async with admin.begin() as conn:
            await conn.exec_driver_sql("ALTER TABLE t_retyped ALTER COLUMN v TYPE bigint")

    try:
        async with engine_at(url, pool_size=1, max_overflow=0) as db:
            for _ in range(6):  # past psycopg's prepare_threshold
                assert await db.fetch_all(READ) == [(1, 10)]
            yield db, migrate
    finally:
        async with admin.begin() as conn:
            await conn.exec_driver_sql("DROP TABLE IF EXISTS t_retyped")
        await admin.dispose()


class TestAfterTheSchemaChanged:
    """As under Core: asyncpg raises once, and SQLAlchemy's adapter invalidates its
    caches so the next statement prepares again; psycopg prepares again itself."""

    async def test_a_read_fails_at_most_once(self, retyped, pg_driver):
        db, migrate = retyped
        await migrate()
        if pg_driver == "asyncpg":
            with pytest.raises(sa.exc.NotSupportedError):
                await db.fetch_all(READ)
        assert await db.fetch_all(READ) == [(1, 10)]

    async def test_inside_a_transaction_too(self, retyped, pg_driver):
        db, migrate = retyped
        await migrate()
        if pg_driver == "asyncpg":
            with pytest.raises(sa.exc.NotSupportedError):
                async with begin(db) as conn:
                    await conn.fetch_all(READ)
        async with begin(db) as conn:
            assert await conn.fetch_all(READ) == [(1, 10)]


class TestAsyncpgSharesCoresCache:
    """asyncpg: one prepared-statement cache per connection, SQLAlchemy's."""

    async def test_the_dialects_name_func_names_rowforms_statements(self, pg_dsn):
        names: list[str] = []

        def name() -> str:
            names.append(f"__rowform_test_{len(names)}__")
            return names[-1]

        async with seeded(pg_url(pg_dsn)):
            pass
        async with engine_at(
            pg_url(pg_dsn),
            connect_args={"prepared_statement_name_func": name, "prepared_statement_cache_size": 0},
        ) as db:
            await db.fetch_all(sa.select(Author))  # the dialect's first-connect queries
            before = len(names)
            for _ in range(3):
                assert len(await db.fetch_all(sa.select(Author))) == 4
            assert len(names) - before == 3, "no cache: every execution prepares, by that name"

