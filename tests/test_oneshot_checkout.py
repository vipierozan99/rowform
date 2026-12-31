"""A one-shot SELECT runs on an ordinary Core connection of the caller's engine:
on sqlite pysqlite sends no `BEGIN` before it, and on postgres it runs in Core's
transaction, as everything else does everywhere. One that writes through a CTE is
committed.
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


READS = ["fetch_all", "fetch_one", "fetch_iter", "execute"]


class TestAOneShotSelectOverAWritingCTE:
    """Postgres runs an INSERT inside a SELECT's `WITH`, so ending that SELECT as a
    read would return the row and lose the write."""

    @staticmethod
    def _writing(shape: str) -> sa.Select:
        insert = sa.insert(Author).values(id=60, name="cte", active=True).returning(Author.id)
        written = insert.cte("w")
        if shape == "selected":
            return sa.select(written.c.id)
        if shape == "through another cte":
            return sa.select(sa.select(written.c.id).cte("x").c.id)
        return sa.select(sa.literal(60)).add_cte(written)

    @staticmethod
    async def _run(db: rf.Engine, read: str, statement) -> list[int]:
        if read == "fetch_all":
            return await db.fetch_all(statement)
        if read == "fetch_one":
            return [await db.fetch_one(statement)]
        if read == "fetch_iter":
            return [n async for n in db.fetch_iter(statement)]
        return list((await db.execute(statement)).scalars())

    @pytest.fixture(params=["asyncpg", "psycopg"])
    async def pg(self, request, pg_dsn):
        """`(driver, engine, written)`, where `written` counts the rows from outside."""
        url = pg_url(pg_dsn, request.param)
        async with engine_at(url) as db, engine_at(url) as elsewhere:
            await seed(db)

            async def written() -> int | None:
                found = sa.select(sa.func.count()).select_from(Author).where(Author.id == 60)
                return await elsewhere.fetch_one(found)

            yield request.param, db, written

    @pytest.mark.parametrize("read", READS)
    async def test_it_is_committed(self, pg, read):
        driver, db, written = pg
        statement = self._writing("selected")
        if (driver, read) == ("psycopg", "fetch_iter"):
            # A stream is a server-side cursor there, which postgres refuses for a write.
            with pytest.raises(sa.exc.DBAPIError, match="data-modifying"):
                await self._run(db, read, statement)
            assert await written() == 0
            return
        assert await self._run(db, read, statement) == [60]
        assert await written() == 1

    @pytest.mark.parametrize("shape", ["through another cte", "beside the select"])
    async def test_wherever_the_statement_holds_it(self, pg, shape):
        _driver, db, written = pg
        assert await db.fetch_all(self._writing(shape)) == [60]
        assert await written() == 1

    async def test_prepared(self, pg):
        _driver, db, written = pg
        assert await db.fetch_all(db.prepare(self._writing("selected"))) == [60]
        assert await written() == 1
