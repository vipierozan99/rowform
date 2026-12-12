"""Connection scopes, transactions and savepoints, on both backends.

All three are SQLAlchemy's — `AsyncEngine.begin()`, `begin_nested()`, `commit()` —
with rowform's statements running through Core on the same connection. So what
is being asserted here is that the two halves agree: that a
savepoint SQLAlchemy opened contains writes rowform issued, and that rolling one
back discards them.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import Author, Book, Tag, seed, sqlite_db

import rowform as rf


class Boom(Exception):
    """Raised on purpose, so a rollback test cannot pass by accident."""


def count_authors():
    return sa.select(sa.func.count()).select_from(Author)


class TestAtomicity:
    async def test_commit_persists_every_statement(self, engine):
        async with engine.begin() as conn:
            await conn.execute(sa.insert(Author.__table__).values(id=50, name="x", active=True))
            await conn.execute(sa.insert(Author.__table__).values(id=51, name="y", active=True))
        assert await engine.fetch_one(count_authors()) == 6

    async def test_an_exception_rolls_the_whole_block_back(self, engine):
        with pytest.raises(Boom):
            async with engine.begin() as conn:
                await conn.execute(
                    sa.insert(Author.__table__).values(id=50, name="x", active=True)
                )
                raise Boom
        assert await engine.fetch_one(count_authors()) == 4

    async def test_the_exception_is_not_swallowed(self, engine):
        with pytest.raises(Boom):
            async with engine.begin():
                raise Boom


class TestConnectIsCommitAsYouGo:
    """`connect()` is SQLAlchemy's other scope: the first statement autobegins,
    and leaving without `commit()` discards the work. That is a footgun rowform's
    old always-committing `transaction()` did not have, and it is kept because it
    is what a SQLAlchemy user expects."""

    async def test_without_commit_the_write_is_discarded(self, engine):
        async with engine.connect() as conn:
            await conn.execute(sa.insert(Author.__table__).values(id=50, name="x", active=True))
        assert await engine.fetch_one(count_authors()) == 4

    async def test_with_commit_it_persists(self, engine):
        async with engine.connect() as conn:
            await conn.execute(sa.insert(Author.__table__).values(id=50, name="x", active=True))
            await conn.commit()
        assert await engine.fetch_one(count_authors()) == 5

    async def test_rollback_discards_explicitly(self, engine):
        async with engine.connect() as conn:
            await conn.execute(sa.insert(Author.__table__).values(id=50, name="x", active=True))
            await conn.rollback()
            assert await conn.fetch_one(count_authors()) == 4

    async def test_the_first_statement_autobegins(self, engine):
        async with engine.connect() as conn:
            assert conn.in_transaction() is False
            await conn.fetch_all(sa.select(Author))
            assert conn.in_transaction() is True

    async def test_a_stream_autobegins_like_any_other_first_statement(self, engine):
        """`fetch_iter` returns its iterator rather than awaiting, so it was the
        one statement that left the scope untransacted — and a `commit()` after
        it then had nothing to end."""
        async with engine.connect() as conn:
            assert conn.in_transaction() is False
            async for _row in conn.fetch_iter(sa.select(Author), chunk=2):
                break
            assert conn.in_transaction() is True


class TestVisibility:
    async def test_reads_its_own_uncommitted_writes(self, engine):
        async with engine.begin() as conn:
            await conn.execute(sa.insert(Author.__table__).values(id=50, name="x", active=True))
            assert await conn.fetch_one(count_authors()) == 5

    async def test_invisible_to_other_connections_until_commit(self, engine):
        async with engine.begin() as tx:
            await tx.execute(sa.insert(Author.__table__).values(id=50, name="x", active=True))
            async with engine.sa_engine.connect() as other:
                count = await other.exec_driver_sql("SELECT count(*) FROM t_authors")
                assert count.scalar() == 4


class TestReadsInsideScopes:
    async def test_fetch_all_hydrates_models(self, engine):
        async with engine.begin() as conn:
            authors = await conn.fetch_all(sa.select(Author).order_by(Author.id))
        assert [a.name for a in authors] == ["ada", "brian", "carol", "dan"]

    async def test_joins_work_inside_a_scope(self, engine):
        async with engine.begin() as conn:
            rows = await conn.fetch_all(
                sa.select(Author, Book).outerjoin(Book).order_by(Author.id, Book.id)
            )
        assert {a.name: b for a, b in rows}["dan"] is None

    async def test_fetch_one(self, engine):
        async with engine.begin() as conn:
            assert (await conn.fetch_one(sa.select(Author).order_by(Author.id))).name == "ada"
            assert await conn.fetch_one(count_authors()) == 4

    async def test_the_engine_and_the_scope_share_plans(self, engine):
        statement = sa.select(Author).order_by(Author.id)
        await engine.fetch_all(statement)
        planned = engine.cached_statements
        async with engine.begin() as conn:
            await conn.fetch_all(statement)
        assert engine.cached_statements == planned, "the scope planned the statement again"

    async def test_execute_with_a_list_is_an_executemany(self, engine):
        async with engine.begin() as conn:
            result = await conn.execute(
                sa.insert(Tag.__table__),
                [{"id": 400 + i, "book_id": 10, "label": "l"} for i in range(3)],
            )
            assert result.returns_rows is False
        assert await engine.fetch_one(sa.select(sa.func.count()).select_from(Tag)) == 5


class TestSavepoints:
    async def test_a_nested_block_reports_itself(self, engine):
        async with engine.begin() as conn:
            assert conn.sa_connection.in_nested_transaction() is False
            async with conn.begin_nested() as sp:
                assert conn.sa_connection.in_nested_transaction() is True
                assert sp.is_active is True

    async def test_inner_failure_keeps_the_outer_work(self, engine):
        async with engine.begin() as conn:
            await conn.execute(sa.insert(Author.__table__).values(id=50, name="x", active=True))
            with pytest.raises(Boom):
                async with conn.begin_nested():
                    await conn.execute(
                        sa.insert(Author.__table__).values(id=51, name="y", active=True)
                    )
                    raise Boom
            assert await conn.fetch_one(count_authors()) == 5
        assert await engine.fetch_one(count_authors()) == 5

    async def test_inner_success_is_kept(self, engine):
        async with engine.begin() as conn, conn.begin_nested():
            await conn.execute(sa.insert(Author.__table__).values(id=50, name="x", active=True))
        assert await engine.fetch_one(count_authors()) == 5

    async def test_outer_failure_discards_a_released_savepoint(self, engine):
        with pytest.raises(Boom):
            async with engine.begin() as conn:
                async with conn.begin_nested():
                    await conn.execute(
                        sa.insert(Author.__table__).values(id=50, name="x", active=True)
                    )
                raise Boom
        assert await engine.fetch_one(count_authors()) == 4

    async def test_an_explicit_savepoint_rollback(self, engine):
        async with engine.begin() as conn:
            async with conn.begin_nested() as sp:
                await conn.execute(
                    sa.insert(Author.__table__).values(id=50, name="x", active=True)
                )
                await sp.rollback()
            assert await conn.fetch_one(count_authors()) == 4


class TestScopeOptions:
    """Options are SQLAlchemy's `execution_options`, so what a backend will and
    will not honour is SQLAlchemy's answer rather than a table maintained here."""

    async def test_an_unknown_isolation_level_is_refused(self, sqlite_engine):
        with pytest.raises(sa.exc.ArgumentError, match="[Ii]nvalid value"):
            async with sqlite_engine.begin(isolation_level="NONSENSE"):
                pass

    async def test_a_level_sqlite_has_is_accepted(self, sqlite_engine):
        async with sqlite_engine.begin(isolation_level="SERIALIZABLE") as conn:
            assert conn.in_transaction() is True

    async def test_no_options_is_a_plain_block(self, sqlite_engine):
        async with sqlite_engine.begin() as conn:
            assert conn.sa_connection.in_nested_transaction() is False


class TestSqliteBeginCost:
    """pysqlite needs a literal `BEGIN` for savepoints to work at all
    (`SqliteDriver.configure`), and *how* it is sent is a measured cost rather
    than a detail: through SQLAlchemy's cursor adapter it is three round trips to
    aiosqlite's worker thread — `cursor()`, `execute()`, `close()` — and on the
    driver connection it is one. Worth 0.10 ms per scope, per request rather than
    per row, which is most of a small read (docs/BENCHMARKS.md).

    Asserted here because nothing else would notice it coming back: the cheaper
    spelling and the expensive one are behaviourally identical, and every test
    above this one passes either way.
    """

    async def test_begin_costs_one_driver_round_trip(self, sqlite_engine, monkeypatch):
        import aiosqlite

        hops: list[str] = []
        original = aiosqlite.Connection._execute

        async def record(self, fn, *args, **kwargs):
            sql = next((a for a in args if isinstance(a, str)), "")
            hops.append(f"{getattr(fn, '__name__', '?')} {sql}".strip())
            return await original(self, fn, *args, **kwargs)

        monkeypatch.setattr(aiosqlite.Connection, "_execute", record)
        async with sqlite_engine.begin() as conn:
            await conn.fetch_all(sa.select(Author))

        select = next(i for i, hop in enumerate(hops) if "SELECT" in hop)
        # `cursor` is the SELECT's own, through Core's adapter.
        assert hops[:select] == ["execute BEGIN", "cursor"], hops

    async def test_wrapping_one_engine_twice_still_sends_one_begin(self, sqlite_engine, monkeypatch):
        """A second registration would send `BEGIN` twice, which pysqlite rejects."""
        import aiosqlite

        second = rf.Engine(sqlite_engine.sa_engine)
        hops: list[str] = []
        original = aiosqlite.Connection._execute

        async def record(self, fn, *args, **kwargs):
            sql = next((a for a in args if isinstance(a, str)), "")
            hops.append(f"{getattr(fn, '__name__', '?')} {sql}".strip())
            return await original(self, fn, *args, **kwargs)

        monkeypatch.setattr(aiosqlite.Connection, "_execute", record)
        async with second.begin() as conn:
            await conn.fetch_all(sa.select(Author))

        assert [hop for hop in hops if "BEGIN" in hop] == ["execute BEGIN"], hops


class TestSqliteEnginesThatShareAPool:
    """`engine.execution_options(...)` returns a second engine over the same pool,
    whose events include the first's. The explicit `BEGIN` (`SqliteDriver.configure`)
    registered on both was sent twice, and sqlite refused the second — for Core's
    own statements on that engine too, not only rowform's.
    """

    @pytest.mark.parametrize("order", ["parent first", "clone first", "clone only"])
    async def test_each_transaction_begins_once(self, sqlite_path, order):
        async with sqlite_db(sqlite_path) as db:
            await seed(db)
        from sqlalchemy.ext.asyncio import create_async_engine

        parent = create_async_engine(f"sqlite+aiosqlite:///{sqlite_path}")
        clone = parent.execution_options(stream_results=False)
        wrap = {"parent first": [parent, clone], "clone first": [clone, parent], "clone only": [clone]}
        engines = [rf.Engine(engine) for engine in wrap[order]]
        try:
            for db in engines:
                async with db.begin() as conn:
                    assert len(await conn.fetch_all(sa.select(Author))) == 4
                    async with conn.begin_nested() as savepoint:
                        await conn.execute(sa.delete(Author.__table__))
                        await savepoint.rollback()
                    assert len(await conn.fetch_all(sa.select(Author))) == 4
            for engine in (parent, clone):
                async with engine.begin() as conn:
                    assert len((await conn.execute(sa.select(Author))).all()) == 4
        finally:
            await parent.dispose()


class TestTheConnectionSurface:
    """What a `Connection` passes through to the `AsyncConnection` under it."""

    async def test_scalar_is_the_first_column_of_the_first_row(self, engine):
        async with engine.connect() as conn:
            assert await conn.scalar(sa.select(Author.name).order_by(Author.id)) == "ada"
            assert await conn.scalar(sa.select(Author.name).where(Author.id == 99)) is None

    async def test_begin_is_sqlalchemys_own_transaction(self, engine):
        async with engine.connect() as conn, conn.sa_connection.begin():
            await conn.execute(sa.insert(Author.__table__).values(id=9, name="i", active=True))
        assert await engine.fetch_all(sa.select(Author.name).where(Author.id == 9)) == ["i"]

    async def test_execution_options_reach_the_next_statement(self, engine):
        """A schema map that points the default schema somewhere that does not exist
        makes the next read fail: the option was read, not merely stored."""
        async with engine.connect() as conn:
            await conn.sa_connection.execution_options(schema_translate_map={None: "nowhere"})
            with pytest.raises(sa.exc.DBAPIError):
                await conn.fetch_all(sa.select(Author))


def _who(literal=None):
    """A read whose answer depends on the value sent: a bind or a literal."""
    match = sa.bindparam("who") if literal is None else literal
    return sa.select(Author.name).where(Author.id == match)


class TestTheScopeSendsThisStatementsValues:
    """Each method on a scope sends the caller's bind values and the statement's own
    literals, not those of the cached compile it shares a shape with."""

    async def test_the_hot_track(self, engine):
        async with engine.connect() as conn:
            for who, name in [(1, "ada"), (2, "brian")]:
                assert await conn.fetch_all(_who(), who=who) == [name]
                assert await conn.fetch_all(_who(who)) == [name]
                assert await conn.fetch_one(_who(), who=who) == name
                assert [n async for n in conn.fetch_iter(_who(), who=who)] == [name]
            assert await conn.fetch_one(_who(99)) is None

    async def test_the_compatibility_track(self, engine):
        async with engine.connect() as conn:
            for who, name in [(1, "ada"), (2, "brian")]:
                assert await conn.scalar(_who(), {"who": who}) == name
                assert await conn.scalar(_who(), who=who) == name
                assert (await conn.scalars(_who(), {"who": who})).all() == [name]
                assert (await conn.scalars(_who(), who=who)).all() == [name]
                assert (await conn.scalars(_who(who))).all() == [name]
                assert await (await conn.stream(_who(), {"who": who})).all() == [(name,)]
                assert await (await conn.stream(_who(), who=who)).all() == [(name,)]
                assert await (await conn.stream(_who(who))).all() == [(name,)]
                streamed = await conn.stream_scalars(_who(), {"who": who}, chunk=1)
                assert await streamed.all() == [name]
                assert await (await conn.stream_scalars(_who(), who=who)).all() == [name]

    async def test_the_writes(self, engine):
        rename = sa.update(Author.__table__).where(Author.id == sa.bindparam("who"))
        async with engine.begin() as conn:
            await conn.execute(rename.values(name="x"), {"who": 1})
            await conn.execute(sa.update(Author.__table__).where(Author.id == 2).values(name="y"))
            await conn.execute(sa.update(Author.__table__).where(Author.id == 3).values(name="z"))
            await conn.execute(
                sa.update(Author.__table__)
                .where(Author.id == sa.bindparam("who"))
                .values(active=sa.bindparam("on")),
                [{"who": 1, "on": False}, {"who": 4, "on": False}],
            )
            for name, who in [("p", 2), ("q", 3)]:
                await conn.execute(
                    sa.update(Author.__table__)
                    .where(Author.id == sa.bindparam("who"))
                    .values(name=name),
                    [{"who": who}],
                )
        assert await engine.fetch_all(
            sa.select(Author.name, Author.active).order_by(Author.id)
        ) == [("x", False), ("p", True), ("q", False), ("dan", False)]
