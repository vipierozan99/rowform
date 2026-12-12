"""A one-shot SELECT fetched whole runs outside a transaction where the driver
allows it: on sqlite, which already runs a statement on its own unless `BEGIN` is
sent, rowform's `BEGIN` listener is told not to send one
(`sa_engine.execution_options(**driver.autocommit)`, the caller's engine and pool).
On postgres it runs in Core's transaction, as everything else does everywhere.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import AUTHORS, Author, begin, engine_at, pg_url, seed, sqlite_url
from sqlalchemy import event

import rowform as rf

NAMES = sorted(a["name"] for a in AUTHORS)
BY_NAME = sa.select(Author).order_by(Author.name)


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request):
    """One URL per driver, for tests that build their engine by hand."""
    if request.param == "sqlite":
        return sqlite_url(request.getfixturevalue("sqlite_path"))
    return pg_url(request.getfixturevalue("pg_dsn"), request.param)


def autocommitted(db: rf.Engine) -> list[bool]:
    """Per statement sent, whether it ran on a connection with the driver's
    autocommit options."""
    seen: list[bool] = []
    wanted = db.driver.autocommit

    def record(conn, *_args) -> None:
        options = conn.get_execution_options()
        seen.append(all(options.get(k) == v for k, v in wanted.items()))

    event.listen(db.sa_engine.sync_engine, "before_cursor_execute", record)
    return seen


class TestAOneShotSelect:
    async def test_runs_without_a_transaction_on_sqlite(self, sqlite_engine):
        seen = autocommitted(sqlite_engine)
        assert [r.name for r in await sqlite_engine.fetch_all(BY_NAME)] == NAMES
        assert (await sqlite_engine.fetch_one(BY_NAME)).name == NAMES[0]
        prepared = sqlite_engine.prepare(BY_NAME)
        assert [r.name for r in await sqlite_engine.fetch_all(prepared)] == NAMES
        assert seen == [True, True, True]

    async def test_everything_else_keeps_its_transaction(self, sqlite_engine):
        engine = sqlite_engine
        seen = autocommitted(engine)
        assert [r.name async for r in engine.fetch_iter(BY_NAME)] == NAMES
        await engine.fetch_all(
            sa.insert(Author).values(id=99, name="zed", active=True).returning(Author)
        )
        assert (await engine.execute(BY_NAME)).scalars().first().name == NAMES[0]
        async with begin(engine) as conn:
            await conn.fetch_all(BY_NAME)
        assert seen == [False] * 4

    async def test_on_sqlite_no_begin_is_sent(self, sqlite_engine, monkeypatch):
        """The wire-level form, in the style of
        `test_transactions.py::TestSqliteBeginCost`: the hops to aiosqlite's worker
        thread are Core's cursor and statement and the reset on return, no `BEGIN`."""
        import aiosqlite

        hops: list[str] = []
        original = aiosqlite.Connection._execute

        async def record(self, fn, *args, **kwargs):
            sql = next((a for a in args if isinstance(a, str)), "")
            hops.append(f"{getattr(fn, '__name__', '?')} {sql}".strip())
            return await original(self, fn, *args, **kwargs)

        monkeypatch.setattr(aiosqlite.Connection, "_execute", record)
        await sqlite_engine.fetch_all(BY_NAME)
        assert any(hop.startswith("execute SELECT") for hop in hops), hops
        assert not any("BEGIN" in hop for hop in hops), hops

    async def test_on_psycopg_it_runs_in_cores_transaction(self, pg_dsn):
        """psycopg's server status is the witness. In autocommit psycopg would keep a
        prepared statement a migration made stale (`test_prepared_statements.py`)."""
        from psycopg.pq import TransactionStatus

        async with engine_at(pg_url(pg_dsn, "psycopg"), pool_size=1, max_overflow=0) as db:
            await seed(db)
            seen: list[tuple[bool, object]] = []

            def record(conn, *_args) -> None:
                raw = conn.connection.driver_connection
                seen.append((raw.autocommit, raw.info.transaction_status))

            # After: psycopg sends its `BEGIN` as the statement executes.
            event.listen(db.sa_engine.sync_engine, "after_cursor_execute", record)
            await db.fetch_all(BY_NAME)
            assert seen == [(False, TransactionStatus.INTRANS)]


async def _kill(db: rf.Engine, driver_conn) -> None:
    """Close the connection underneath rowform and the pool, the way a server
    restart or a killed backend does, while it sits idle in the pool."""
    if db.dialect.name == "sqlite":
        # The sqlite3 connection belongs to aiosqlite's worker thread, so it is
        # closed there; the aiosqlite wrapper stays "open" and the next statement
        # raises pysqlite's `Cannot operate on a closed database`.
        await driver_conn._execute(driver_conn._connection.close)
    else:
        await driver_conn.close()


async def _read(db: rf.Engine, path: str) -> list[str]:
    if path == "fetch_all":
        return [r.name for r in await db.fetch_all(BY_NAME)]
    if path == "fetch_iter":
        return [r.name async for r in db.fetch_iter(BY_NAME)]
    async with begin(db) as conn:
        return [r.name for r in await conn.fetch_all(BY_NAME)]


class TestADeadConnectionIsRetired:
    """A pool of one, so the second read can only succeed if the first one's
    connection was not handed back: Core invalidates it."""

    @pytest.mark.parametrize("path", ["fetch_all", "fetch_iter", "begin"])
    async def test_the_next_read_gets_a_live_connection(self, url, path):
        async with engine_at(
            url, poolclass=sa.pool.AsyncAdaptedQueuePool, pool_size=1, max_overflow=0
        ) as db:
            await seed(db)
            async with db.sa_engine.connect() as conn:
                victim = (await conn.get_raw_connection()).driver_connection
            await _kill(db, victim)
            invalidated: list[object] = []
            event.listen(db.sa_engine.sync_engine.pool, "invalidate", lambda *a: invalidated.append(a))

            with pytest.raises(Exception):  # noqa: B017 -- the driver's own error, deliberately
                await _read(db, path)
            assert invalidated, "the dead connection went back into the pool"
            assert await _read(db, path) == NAMES
