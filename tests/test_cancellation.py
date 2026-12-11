"""A query cancelled mid-flight must leave the pool usable.

This is not a rare case: under any web framework a client that disconnects
cancels the handler's task, and the handler may well be awaiting a query. What
happens next was previously undefined — the library caught `CancelledError`
nowhere.

Measured before anything was written, on all three engines and all three paths
(a plain read, a stream, and a read inside a transaction): **asyncpg and psycopg
were already correct**, because both drivers cancel server-side and hand back a
clean connection. **sqlite stalled the pool every time.** aiosqlite runs each
statement in a worker thread, and cancelling the awaiting task does not stop that
thread, so the connection went back to the pool with the abandoned statement
still running — the next borrower queued behind work nobody wanted, which looks
exactly like a leak. The sqlite driver now interrupts a read where the cancellation
lands, before any rollback — rowform's or SQLAlchemy's — queues behind it; a write
inside a transaction is left to `begin()`, because interrupting it rolls the whole
transaction back, and inside a savepoint it waits, as under Core.

That measurement predates the move onto SQLAlchemy's pool, so these tests are
what carry the claim now rather than the note above: the pool being SQLAlchemy's
is exactly the sort of change that could make "hands back a clean connection"
stop being true without anything saying so.

The statements here are slow enough to still be running when cancelled and no
slower, so the suite does not pay for this.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import pytest
import sqlalchemy as sa
from conftest import Author, Tag, seed, sqlite_db
from sqlalchemy import event
from sqlalchemy.util import await_only

# A statement that is still running a quarter of a second in. sqlite has no
# sleep, so a recursive CTE counts instead; `.columns()` makes it something the
# planner will accept as returning rows.
SLOW_SQLITE = sa.text(
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 300000000)"
    " SELECT count(*) AS n FROM c"
).columns(sa.column("n"))
SLOW_PG = sa.select(sa.func.pg_sleep(30))


def slow_for(engine) -> Any:
    return SLOW_SQLITE if engine.dialect.name == "sqlite" else SLOW_PG


async def cancel_after(coro_factory, delay: float = 0.25) -> None:
    """Start `coro_factory()`, cancel it once it is genuinely in flight, and require it
    to unwind promptly: a task that takes the statement's whole run to finish
    cancelling holds its connection all that while."""
    task = asyncio.create_task(coro_factory())
    await asyncio.sleep(delay)
    task.cancel()
    done, _ = await asyncio.wait([task], timeout=5)
    assert done, "the cancelled task was still unwinding 5s later"
    with pytest.raises(asyncio.CancelledError):
        await task


def _idle_connections(pool) -> list[Any]:
    """The driver connections sitting in a SQLAlchemy pool's queue.

    Absent the fix under test the abandoned connection is one of these: it went
    back to the pool with its statement still running. SQLAlchemy exposes no
    public way to enumerate them, so this reaches in and returns nothing if the
    shape changes — it runs on the failure path only, where the worst outcome is
    that the failure arrives slowly again.
    """
    try:
        records = list(pool._pool._queue._queue)
    except AttributeError:
        return []
    return [r.driver_connection for r in records if r.driver_connection is not None]


async def assert_usable(engine, expected: list[str]) -> None:
    """The pool hands back a working connection, promptly and with the right rows.

    The timeout is the assertion: without it a stalled pool hangs the suite
    instead of failing it.
    """
    try:
        rows = await asyncio.wait_for(
            engine.fetch_all(sa.select(Author).order_by(Author.id)), timeout=10
        )
    except TimeoutError:
        # Only reached when the fix under test is absent. The abandoned CTE is
        # still running, so fixture teardown would queue `dispose()` behind it and
        # the failure would arrive slowly; interrupt first so it arrives now.
        if engine.dialect.name == "sqlite":
            for conn in _idle_connections(engine.sa_engine.pool):
                await conn.interrupt()
        raise
    assert [a.name for a in rows] == expected


@pytest.fixture
async def names(engine):
    return [a.name for a in await engine.fetch_all(sa.select(Author).order_by(Author.id))]


class TestThePoolSurvives:
    async def test_a_cancelled_read(self, engine, names):
        await cancel_after(lambda: engine.fetch_one(slow_for(engine)))
        await assert_usable(engine, names)

    async def test_a_cancelled_stream(self, engine, names):
        """The connection is held across the consumer's awaits, so cancellation
        can land while nothing is executing on it."""

        async def consume():
            async for _row in engine.fetch_iter(sa.select(Author), chunk=1):
                await asyncio.sleep(30)

        await cancel_after(consume)
        await assert_usable(engine, names)

    async def test_a_cancellation_inside_a_transaction(self, engine, names):
        async def in_transaction():
            async with engine.begin() as conn:
                await conn.fetch_one(slow_for(engine))

        await cancel_after(in_transaction)
        await assert_usable(engine, names)

    async def test_a_cancellation_inside_a_savepoint(self, engine, names):
        """The savepoint's rollback is SQLAlchemy's, so the statement has to be
        interrupted where the cancellation lands, not by a rowform scope."""

        async def in_savepoint():
            async with engine.begin() as conn, conn.begin_nested():
                await conn.fetch_one(slow_for(engine))

        await cancel_after(in_savepoint)
        await assert_usable(engine, names)

    async def test_a_cancellation_inside_sqlalchemys_own_transaction(self, engine, names):
        async def bound():
            async with engine.sa_engine.begin() as their, engine.connect(bind=their) as conn:
                await conn.fetch_one(slow_for(engine))

        await cancel_after(bound)
        await assert_usable(engine, names)

    async def test_repeated_cancellations_do_not_drain_a_small_pool(self, sqlite_path):
        """The failing shape: with two connections, three abandoned statements
        used to be enough to stall everything that came after."""
        async with sqlite_db(sqlite_path, pool_size=1, max_overflow=1) as db:
            await seed(db)
            expected = [a.name for a in await db.fetch_all(sa.select(Author).order_by(Author.id))]
            for _ in range(3):
                await cancel_after(lambda: db.fetch_one(SLOW_SQLITE))
                await assert_usable(db, expected)


#: SLOW_SQLITE's count, as a string for the driver and as a value in a write.
SLOW_COUNT = (
    "(WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 300000000)"
    " SELECT count(*) FROM c)"
)


class TestEverySqliteCallIsInterrupted:
    """Each way a statement reaches aiosqlite, cancelled where an unwinding rollback
    would otherwise wait it out. A read is interrupted where it runs; a write is
    interrupted by `begin()`, since sqlite takes the transaction with it."""

    async def _cancelled(self, engine, scope, run):
        names = [a.name for a in await engine.fetch_all(sa.select(Author).order_by(Author.id))]

        async def cancelled():
            async with scope(engine) as conn:
                await run(conn)

        await cancel_after(cancelled)
        await assert_usable(engine, names)

    async def test_a_stream_in_a_savepoint(self, sqlite_engine):
        async def run(conn):
            async for _ in await conn.stream(SLOW_SQLITE):
                pass

        await self._cancelled(sqlite_engine, _savepoint, run)

    @pytest.mark.parametrize("quick", ["1", "1, 2"], ids=["first fetch", "later fetch"])
    async def test_a_stream_between_chunks_in_a_savepoint(self, sqlite_engine, quick):
        """The rows in `quick` come at once and the last after the whole count. sqlite
        reads a row ahead, so with one row quick the cancellation lands in the first
        fetch, with two in a later one; in neither in the execute."""
        sql = (
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 300000000)"
            " SELECT x FROM c WHERE x IN (QUICK, 300000000)"
        )
        rows = sa.text(sql.replace("QUICK", quick)).columns(sa.column("x"))

        async def run(conn):
            async for _ in await conn.stream(rows, chunk=1):
                pass

        await self._cancelled(sqlite_engine, _savepoint, run)

    async def test_a_driver_sql_read_in_a_savepoint(self, sqlite_engine):
        read = f"SELECT {SLOW_COUNT}"
        await self._cancelled(sqlite_engine, _savepoint, lambda conn: conn.exec_driver_sql(read))

    async def test_a_write_in_a_transaction(self, sqlite_engine):
        insert = sa.text(f"INSERT INTO t_tags (id, book_id, label) SELECT :id, 10, {SLOW_COUNT}")
        await self._cancelled(
            sqlite_engine, lambda e: e.begin(), lambda conn: conn.execute(insert, {"id": 900})
        )
        assert await sqlite_engine.fetch_all(sa.select(Tag.id).where(Tag.id == 900)) == []


class TestTheLockGoesWithTheConnection:
    async def test_a_cancelled_stream_leaves_the_file_writable(self, sqlite_path):
        """sqlite keeps an open cursor's lock past its connection's close, until the
        statement is finalized; Core's invalidation closes only the connection, so
        the lock would last as long as anything referenced the cursor."""
        async with sqlite_db(sqlite_path) as db:
            await seed(db)

            async def cancel_here() -> None:
                asyncio.current_task().cancel()
                await asyncio.sleep(0)

            def after(*_args: Any) -> None:
                event.remove(db.sa_engine.sync_engine, "after_cursor_execute", after)
                await_only(cancel_here())

            event.listen(db.sa_engine.sync_engine, "after_cursor_execute", after)

            async def stream() -> None:
                async for _ in db.fetch_iter(sa.select(Author), chunk=1):
                    pass

            task = asyncio.create_task(stream())  # held: its traceback holds the cursor
            await asyncio.wait([task])
            assert task.cancelled()
            async with sqlite_db(sqlite_path, connect_args={"timeout": 0.1}) as other:
                await other.execute(sa.delete(Tag))


@asynccontextmanager
async def _savepoint(engine):
    async with engine.begin() as conn, conn.begin_nested():
        yield conn


class TestTimeouts:
    async def test_asyncio_timeout_is_the_timeout_mechanism(self, engine, names):
        """There is no `timeout=` argument: `asyncio.timeout()` composes with the
        cancellation handling above, so it needs no help from the library."""
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.25):
                await engine.fetch_one(slow_for(engine))

        await assert_usable(engine, names)
