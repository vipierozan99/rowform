"""A one-shot SELECT runs on an ordinary Core connection of the caller's engine:
on sqlite pysqlite sends no `BEGIN` before it, and on postgres it runs in Core's
transaction, as everything else does everywhere.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import AUTHORS, Author, engine_at, pg_url, seed, sqlite_url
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


class TestAOneShotSelect:
    async def test_on_sqlite_no_begin_is_sent(self, sqlite_engine, monkeypatch):
        """The wire-level form, in the style of
        `test_transactions.py::TestSqliteTransactionsStayPysqlites`: the hops to aiosqlite's worker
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
    async with db.begin() as conn:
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
