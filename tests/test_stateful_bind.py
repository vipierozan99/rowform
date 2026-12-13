"""Any sequence of Core and rowform work in one transaction, against a model of it.

`test_bind.py` checks that a bound rowform connection is *the same transaction*
as the session or connection it was handed, over sequences someone picked: write
then read, write then roll back. Goal 2 is a claim about every sequence: rowform
and Core writing, reading, opening and releasing savepoints, rolling back to them,
committing and rolling back, in any order, through an `AsyncSession` or an
`AsyncConnection`.

So the sequence is generated. A dict models what the transaction holds and a
stack of its snapshots the savepoints; after every step, rowform and Core each
read the table inside the transaction and must see the model, and on postgres a
second connection outside it must see only what was committed.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import sqlalchemy as sa
from conftest import bound, examples, pg_url, sqlite_savepoint_recipe, sqlite_url
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

import rowform as rf

T = sa.Table(
    "t_stateful",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
    sa.Column("n", sa.Integer, nullable=False),
)
READ = sa.select(T.c.id, T.c.n).order_by(T.c.id)
N = st.integers(min_value=-1000, max_value=1000)


class SharedTransaction(RuleBasedStateMachine):
    url: str

    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.sa_engine = create_async_engine(self.url)
        if self.sa_engine.dialect.name == "sqlite":
            # The model's savepoints are transactional ones, which pysqlite's are not.
            sqlite_savepoint_recipe(self.sa_engine)
        self.db = rf.Engine(self.sa_engine)
        self.committed: dict[int, int] = {}
        self.pending: dict[int, int] = {}
        self.savepoints: list[tuple[Any, dict[int, int]]] = []
        self.next_id = 1
        self.owner: Any = None

    def run(self, coroutine: Any) -> Any:
        return self.loop.run_until_complete(coroutine)

    @initialize(kind=st.sampled_from(["session", "connection"]))
    def open(self, kind: str) -> None:
        async def go() -> Any:
            async with self.sa_engine.begin() as conn:
                await conn.execute(sa.delete(T))
            if kind == "session":
                return AsyncSession(self.sa_engine)
            conn = await self.sa_engine.connect()
            await conn.begin()
            return conn

        self.owner = self.run(go())

    def teardown(self) -> None:
        async def go() -> None:
            if self.owner is not None:
                await self.owner.close()
            await self.sa_engine.dispose()

        try:
            self.run(go())
        finally:
            self.loop.close()

    # --- writes, half through Core, half through rowform -------------------------

    async def _core(self, statement: Any, parameters: Any = None) -> None:
        await self.owner.execute(statement, parameters)

    async def _rowform(self, statement: Any, parameters: Any = None) -> None:
        async with bound(self.db, self.owner) as conn:
            await conn.execute(statement, parameters)

    def _write(self, through: str, statement: Any, parameters: Any = None) -> None:
        self.run((self._core if through == "core" else self._rowform)(statement, parameters))

    @rule(through=st.sampled_from(["core", "rowform"]), n=N)
    def insert(self, through: str, n: int) -> None:
        id = self.next_id
        self.next_id += 1
        self._write(through, sa.insert(T).values(id=id, n=n))
        self.pending[id] = n

    @rule(through=st.sampled_from(["core", "rowform"]), ns=st.lists(N, min_size=1, max_size=3))
    def insert_many(self, through: str, ns: list[int]) -> None:
        rows = [{"id": self.next_id + i, "n": n} for i, n in enumerate(ns)]
        self.next_id += len(ns)
        self._write(through, sa.insert(T), rows)
        self.pending |= {row["id"]: row["n"] for row in rows}

    @precondition(lambda self: self.pending)
    @rule(through=st.sampled_from(["core", "rowform"]), data=st.data(), n=N)
    def update(self, through: str, data: Any, n: int) -> None:
        id = data.draw(st.sampled_from(sorted(self.pending)))
        self._write(through, sa.update(T).where(T.c.id == id).values(n=n))
        self.pending[id] = n

    @precondition(lambda self: self.pending)
    @rule(through=st.sampled_from(["core", "rowform"]), data=st.data())
    def delete(self, through: str, data: Any) -> None:
        id = data.draw(st.sampled_from(sorted(self.pending)))
        self._write(through, sa.delete(T).where(T.c.id == id))
        del self.pending[id]

    @rule(through=st.sampled_from(["core", "rowform"]))
    def increment_all(self, through: str) -> None:
        """One statement over every row, so a write rowform missed shows up later."""
        self._write(through, sa.update(T).values(n=T.c.n + 1))
        self.pending = {id: n + 1 for id, n in self.pending.items()}

    # --- the transaction, always through its owner ---------------------------------

    @rule()
    def savepoint(self) -> None:
        nested = self.run(self.owner.begin_nested())
        self.savepoints.append((nested, dict(self.pending)))

    @precondition(lambda self: self.savepoints)
    @rule()
    def release_savepoint(self) -> None:
        nested, _ = self.savepoints.pop()
        self.run(nested.commit())

    @precondition(lambda self: self.savepoints)
    @rule()
    def rollback_to_savepoint(self) -> None:
        nested, snapshot = self.savepoints.pop()
        self.run(nested.rollback())
        self.pending = snapshot

    @rule()
    def commit(self) -> None:
        async def go() -> None:
            await self.owner.commit()
            if isinstance(self.owner, sa.ext.asyncio.AsyncConnection):
                await self.owner.begin()

        self.run(go())
        self.committed = dict(self.pending)
        self.savepoints.clear()

    @rule()
    def rollback(self) -> None:
        async def go() -> None:
            await self.owner.rollback()
            if isinstance(self.owner, sa.ext.asyncio.AsyncConnection):
                await self.owner.begin()

        self.run(go())
        self.pending = dict(self.committed)
        self.savepoints.clear()

    # --- what everyone sees ---------------------------------------------------------

    @invariant()
    def inside_the_transaction_both_see_the_model(self) -> None:
        if self.owner is None:
            return

        async def go() -> tuple[Any, Any]:
            through_core = [tuple(row) for row in await self.owner.execute(READ)]
            async with bound(self.db, self.owner) as conn:
                through_rowform = await conn.fetch_all(READ)
            return through_core, through_rowform

        through_core, through_rowform = self.run(go())
        expected = sorted(self.pending.items())
        assert through_rowform == expected
        assert through_core == expected

    @invariant()
    def outside_it_only_the_committed_rows(self) -> None:
        """postgres only: a sqlite reader would wait on the writer's lock."""
        if self.owner is None or self.db.dialect.name == "sqlite":
            return
        assert self.run(self.db.fetch_all(READ)) == sorted(self.committed.items())


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request, tmp_path):
    if request.param == "sqlite":
        url = sqlite_url(str(tmp_path / "stateful.sqlite3"))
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


def test_core_and_rowform_in_one_transaction(url):
    machine = type("Machine", (SharedTransaction,), {"url": url})
    run_state_machine_as_test(
        machine,
        settings=settings(
            max_examples=examples(40),
            stateful_step_count=25,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        ),
    )
