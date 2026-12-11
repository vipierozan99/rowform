"""Cancellation at a generated point in a generated workload.

`test_cancellation.py` cancels three shapes of work at one point each, by
wall-clock delay. Where cancellation lands matters more than when: before a
statement is sent, after its answer arrived but before the scope committed,
between two chunks of a stream, on the way into a transaction.

So the workload is generated (reads, streams, one-shot writes, executemanys,
`begin()` scopes, `connect()` scopes that commit or not) and so is the point:
the k-th call into the driver cancels its own task, just before or just after
doing its work. The point is deterministic, so a failure shrinks and replays.

Afterwards, whatever the point: every connection is back in the pool, the next
one out is clean and answers, and the table is what the operations that finished
left, plus the cancelled one entirely or not at all.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest
import sqlalchemy as sa
from conftest import engine_at, examples, pg_url, sqlite_url
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy.ext.asyncio import create_async_engine

T = sa.Table(
    "t_cancel_prop",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
    sa.Column("n", sa.Integer, nullable=False),
)
READ = sa.select(T.c.id, T.c.n).order_by(T.c.id)
SEEDED = {1: 10, 2: 20, 3: 30}
DRIVER_CALLS = ("fetch", "execute", "execute_many", "enter_transaction")


@st.composite
def workloads(draw) -> list[tuple[Any, ...]]:
    next_id = iter(range(100, 10_000))
    writes = st.integers(1, 3).map(lambda count: [(next(next_id), count) for _ in range(count)])
    ops = []
    for _ in range(draw(st.integers(1, 5))):
        kind = draw(
            st.sampled_from(["read", "stream", "write", "many", "begin", "connect", "connect"])
        )
        if kind in ("read", "stream"):
            ops.append((kind,))
        elif kind == "write":
            ops.append((kind, draw(writes)[:1]))
        elif kind == "connect":
            ops.append((kind, draw(writes), draw(st.booleans())))
        else:
            ops.append((kind, draw(writes)))
    return ops


def _applied(state: dict[int, int], op: tuple[Any, ...]) -> dict[int, int]:
    """The table after `op` finished."""
    if op[0] in ("read", "stream") or (op[0] == "connect" and not op[2]):
        return state
    return state | dict(op[1])


async def _perform(db: Any, op: tuple[Any, ...]) -> None:
    kind = op[0]
    if kind == "read":
        assert dict(await db.fetch_all(READ)).keys() >= SEEDED.keys()
    elif kind == "stream":
        async for _row in db.fetch_iter(READ, chunk=1):
            await asyncio.sleep(0)
    elif kind == "write":
        ((id, n),) = op[1]
        await db.execute(sa.insert(T).values(id=id, n=n))
    elif kind == "many":
        await db.execute_many(sa.insert(T), [{"id": id, "n": n} for id, n in op[1]])
    elif kind == "begin":
        async with db.begin() as conn:
            for id, n in op[1]:
                await conn.execute(sa.insert(T).values(id=id, n=n))
            await conn.fetch_all(READ)
    else:
        async with db.connect() as conn:
            for id, n in op[1]:
                await conn.execute(sa.insert(T).values(id=id, n=n))
            if op[2]:
                await conn.commit()


def _arm(db: Any, at: int, after: bool) -> list[int]:
    """Make the `at`-th driver call cancel the task making it. Returns the call log;
    appending to it past `at` disarms it."""
    calls: list[int] = []
    driver = db.driver

    async def cancel_here() -> None:
        current = asyncio.current_task()
        assert current is not None
        current.cancel()
        await asyncio.sleep(0)

    def wrap(name: str) -> None:
        real = getattr(driver, name)

        async def call(*args: Any, **kwargs: Any) -> Any:
            calls.append(len(calls) + 1)
            hit = len(calls) == at
            if hit and not after:
                await cancel_here()
            result = await real(*args, **kwargs)
            if hit and after:
                await cancel_here()
            return result

        setattr(driver, name, call)

    for name in DRIVER_CALLS:
        wrap(name)
    real_stream = driver.stream

    async def stream(*args: Any, **kwargs: Any) -> Any:
        # Closed here, as rowform closes the generator it holds: this one.
        async with contextlib.aclosing(real_stream(*args, **kwargs)) as chunks:
            async for chunk in chunks:
                calls.append(len(calls) + 1)
                hit = len(calls) == at
                if hit and not after:
                    await cancel_here()
                yield chunk
                if hit and after:
                    await cancel_here()

    driver.stream = stream
    return calls


async def _driver_idle(db: Any) -> bool:
    """No transaction left open on a connection fresh out of the pool, at the driver."""
    async with db.sa_engine.connect() as conn:
        raw = (await conn.get_raw_connection()).driver_connection
        name = db.dialect.driver
        if name == "asyncpg":
            return not raw.is_in_transaction()
        if name == "psycopg":
            return raw.info.transaction_status == raw.info.transaction_status.IDLE
        return not raw.in_transaction


async def _scenario(url: str, ops: list[tuple[Any, ...]], at: int, after: bool) -> None:
    async with engine_at(url, pool_size=2, max_overflow=0) as db:
        async with db.sa_engine.begin() as conn:
            await conn.execute(sa.delete(T))
            await conn.execute(sa.insert(T), [{"id": i, "n": n} for i, n in SEEDED.items()])

        started: list[int] = []
        calls = _arm(db, at, after)

        async def workload() -> None:
            for index, op in enumerate(ops):
                started.append(index)
                await _perform(db, op)

        task = asyncio.create_task(workload())
        await asyncio.wait([task])
        reached = len(calls)
        calls.extend([0] * at)  # disarmed: the checks below run uncancelled
        cancelled = task.cancelled()
        if not cancelled:
            task.result()  # anything else is a failure of its own
        assert cancelled == (reached >= at), f"{reached} driver calls, cancel at {at}"

        assert db.sa_engine.pool.checkedout() == 0
        assert await asyncio.wait_for(_driver_idle(db), timeout=10)
        left = dict(await asyncio.wait_for(db.fetch_all(READ), timeout=10))

        state = dict(SEEDED)
        for op in ops[: started[-1]] if cancelled else ops:
            state = _applied(state, op)
        if cancelled:
            assert left in (state, _applied(state, ops[started[-1]])), (left, state)
        else:
            assert left == state


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request, tmp_path):
    if request.param == "sqlite":
        url = sqlite_url(str(tmp_path / "cancel.sqlite3"))
    else:
        url = pg_url(request.getfixturevalue("pg_dsn"), request.param)

    async def table(create: bool) -> None:
        sa_engine = create_async_engine(url)
        async with sa_engine.begin() as conn:
            await conn.run_sync(T.metadata.drop_all)
            if create:
                await conn.run_sync(T.metadata.create_all)
        await sa_engine.dispose()

    asyncio.run(table(create=True))
    yield url
    asyncio.run(table(create=False))


@settings(
    max_examples=examples(80),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(ops=workloads(), at=st.integers(1, 12), after=st.booleans())
def test_a_cancelled_workload_leaves_a_whole_pool(url, ops, at, after):
    asyncio.run(_scenario(url, ops, at, after))
