"""The two ways to see what the library is doing: an `observer` per statement,
and `logging.getLogger("rowform")` at DEBUG.

Both exist because a service needs to answer "which query was slow" without
reaching into SQLAlchemy, and because there was previously no way to answer it
at all — the library imported `logging` nowhere.

The hook is on the caller's path, so the cost of *not* using it is part of the
contract: `observer=None` is one attribute load and a branch per statement, and
nothing per row.
"""

from __future__ import annotations

import logging
import warnings
from contextlib import aclosing

import pytest
import sqlalchemy as sa
from conftest import Author, seed, sqlite_db
from sqlalchemy import event
from sqlalchemy.engine.interfaces import CacheStats

import rowform as rf


class TestObserver:
    async def test_a_read_reports_sql_duration_and_row_count(self, engine):
        seen: list[tuple[str, float, int | None]] = []
        engine.observer = lambda *call: seen.append(call)

        rows = await engine.fetch_all(sa.select(Author).order_by(Author.id))

        assert len(seen) == 1
        sql, seconds, count, _cache = seen[0]
        assert "t_authors" in sql
        assert 0 <= seconds < 10
        assert count == len(rows)

    async def test_a_read_through_execute_reports_its_row_count(self, engine):
        seen: list[tuple[str, float, int | None]] = []
        engine.observer = lambda *call: seen.append(call)

        async with engine.connect() as conn:
            rows = (await conn.execute(sa.select(Author))).all()

        assert [count for _sql, _seconds, count, _cache in seen] == [len(rows)]

    async def test_a_drained_stream_reports_its_total_once(self, engine):
        seen: list[tuple[str, float, int | None]] = []
        engine.observer = lambda *call: seen.append(call)

        async with engine.connect() as conn:
            result = await conn.stream(sa.select(Author).order_by(Author.id), chunk=3)
            names = [a.name async for a in result.scalars()]

        assert len(seen) == 1
        sql, seconds, count, _cache = seen[0]
        assert "t_authors" in sql
        assert 0 <= seconds < 10
        assert count == len(names) == 4

    async def test_a_write_reports_none_for_the_row_count(self, engine):
        """`execute()` already returns the driver's own report, which is a rowcount
        on some drivers and a status tag on others; the observer does not
        normalise it."""
        seen: list[tuple[str, float, int | None]] = []
        engine.observer = lambda *call: seen.append(call)

        await engine.execute(
            sa.insert(Author.__table__).values(id=7001, name="edsger", active=True)
        )

        assert len(seen) == 1
        assert seen[0][2] is None

    async def test_an_executemany_is_reported_once(self, engine):
        seen: list[tuple[str, float, int | None]] = []
        engine.observer = lambda *call: seen.append(call)

        await engine.execute(
            sa.insert(Author.__table__),
            [
                {"id": 7101, "name": "alan", "active": True},
                {"id": 7102, "name": "grace", "active": True},
            ],
        )

        assert len(seen) == 1

    async def test_statements_inside_a_transaction_are_reported(self, engine):
        """Transaction writes go straight to the driver hooks rather than through
        `Engine.execute`, so they need their own call — the case a hook wired only
        into the engine would silently miss."""
        seen: list[tuple[str, float, int | None]] = []
        engine.observer = lambda *call: seen.append(call)

        async with engine.begin() as conn:
            await conn.execute(
                sa.insert(Author.__table__).values(id=7201, name="ken", active=True)
            )
            await conn.fetch_all(sa.select(Author))

        assert len(seen) == 2

    async def test_each_of_rowforms_statements_in_a_scope_reports_its_sql_and_time(self, engine):
        """The caller's own Core statement on the same connection is not rowform's
        to report: Core's events, or its echo, already see it."""
        seen: list[tuple[str, float, int | None]] = []
        engine.observer = lambda *call: seen.append(call)

        async with engine.begin() as conn:
            await conn.execute(sa.update(Author.__table__).values(active=True))
            await conn.execute(
                sa.update(Author.__table__).where(Author.id == sa.bindparam("who")),
                [{"who": 1, "active": False}],
            )
            await conn.sa_connection.exec_driver_sql("UPDATE t_authors SET active = false")

        assert [sql.split()[0] for sql, *_ in seen] == ["UPDATE"] * 2
        assert all(0 <= seconds < 10 for _sql, seconds, *_ in seen)

    async def test_an_abandoned_stream_is_still_reported(self, engine):
        """`fetch_iter` reports once, at the end, with the total row count — and
        the line that did it sat after the loop, so a consumer that gave up half
        way never reached it. An abandoned export is exactly the stream an
        observer is for. It now reports from a `finally`.

        `aclosing` because that is what makes an abandoned async generator finish
        *here* rather than whenever it is collected — the same reason it is the
        right way to leave `fetch_iter` early at all.
        """
        seen: list[tuple[str, float, int | None]] = []
        engine.observer = lambda *call: seen.append(call)

        rows = engine.fetch_iter(sa.select(Author).order_by(Author.id), chunk=1)
        async with aclosing(rows):
            async for _ in rows:
                break

        assert len(seen) == 1
        sql, duration, delivered, _cache = seen[0]
        assert "SELECT" in sql.upper()
        assert duration >= 0
        # What was delivered, not what the statement would have produced.
        assert delivered == 1

    async def test_a_statement_that_raises_is_not_reported(self, engine):
        """`Observer` has no way to carry an error; Core's `handle_error` event does,
        and hears a rowform statement as it hears any other."""
        seen: list[tuple] = []
        failed: list[str | None] = []
        engine.observer = lambda *call: seen.append(call)
        event.listen(
            engine.sa_engine.sync_engine,
            "handle_error",
            lambda context: failed.append(context.statement),
        )
        missing = sa.select(sa.column("nope")).select_from(Author.__table__)
        taken = sa.insert(Author.__table__).values(id=1, name="taken", active=True)

        with pytest.raises(sa.exc.DBAPIError):
            await engine.fetch_all(missing)
        with pytest.raises(sa.exc.DBAPIError):
            _ = [row async for row in engine.fetch_iter(missing)]
        with pytest.raises(sa.exc.IntegrityError):
            await engine.execute(taken)

        assert seen == []
        assert [sql.split()[0] for sql in failed if sql] == ["SELECT", "SELECT", "INSERT"]

    async def test_a_copy_that_raises_is_not_reported(self, pg_engine):
        seen: list[tuple] = []
        pg_engine.observer = lambda *call: seen.append(call)
        with pytest.raises(sa.exc.IntegrityError):
            await pg_engine.copy_in(Author.__table__, [{"id": 1, "name": "x", "active": True}])
        assert seen == []

    async def test_a_stream_that_raises_part_way_reports_what_it_delivered(self, pg_engine):
        """The statement itself succeeded; a later fetch did not. The adapter fetches 50
        rows at a time, so the failure sits well past the first; asyncpg's error in a fetch is unwrapped,
        as in Core."""
        seen: list[tuple] = []
        pg_engine.observer = lambda *call: seen.append(call)
        series = sa.func.generate_series(1, 200).column_valued("n")
        delivered: list[int] = []
        with pytest.raises(Exception, match="division by zero"):
            async for n in pg_engine.fetch_iter(sa.select(1000 / (150 - series)), chunk=10):
                delivered.append(n)
        assert delivered
        assert [rows for _sql, _seconds, rows, _cache in seen] == [len(delivered)]

    async def test_it_can_be_passed_to_the_constructor(self, sqlite_path):
        seen: list[tuple[str, float, int | None]] = []
        async with sqlite_db(sqlite_path, observer=lambda *c: seen.append(c)) as db:
            await seed(db)
            await db.fetch_all(sa.select(Author))
        assert seen

    async def test_none_is_the_default_and_nothing_breaks(self, engine):
        assert engine.observer is None
        assert await engine.fetch_all(sa.select(Author))

    async def test_an_observer_attached_mid_statement_reports_no_uptime(self, sqlite_engine):
        """Every statement is timed whether or not an observer is attached, so one
        attached while a statement runs reports that statement with its own
        duration, never a `start` of 0.0 and the whole process uptime (F4)."""
        seen: list[tuple[str, float, int | None]] = []

        def attach(*_args):
            sqlite_engine.observer = lambda *call: seen.append(call)

        event.listen(sqlite_engine.sa_engine.sync_engine, "before_cursor_execute", attach)
        assert sqlite_engine.observer is None

        await sqlite_engine.fetch_all(sa.select(Author))
        assert len(seen) == 1
        assert 0 <= seen[0][1] < 10

    async def test_a_slow_query_log_is_the_shape_this_is_for(self, engine, caplog):
        """The motivating use case, wired end to end."""
        log = logging.getLogger("myapp.sql")
        threshold = 0.0  # every statement, so the assertion is not timing-dependent

        def warn_if_slow(sql: str, seconds: float, rows: int | None, cache: object) -> None:
            if seconds >= threshold:
                log.warning("slow query %.6fs rows=%s: %s", seconds, rows, sql)

        engine.observer = warn_if_slow
        with caplog.at_level(logging.WARNING, logger="myapp.sql"):
            await engine.fetch_all(sa.select(Author))

        assert any("slow query" in record.message for record in caplog.records)


class TestLogging:
    @pytest.mark.own_cache
    async def test_hydrating_is_logged_at_debug(self, sqlite_path, caplog):
        async with sqlite_db(sqlite_path) as db:
            await seed(db)
            with caplog.at_level(logging.DEBUG, logger="rowform"):
                await db.fetch_all(sa.select(Author).limit(1))

        messages = [r.message for r in caplog.records if r.name == "rowform"]
        assert any("hydrator built:" in m for m in messages)

    @pytest.mark.own_cache
    async def test_the_logged_hydrator_is_the_generated_source(self, sqlite_path, caplog):
        """The codegen is inspectable from a log, not only from `__source__`."""
        async with sqlite_db(sqlite_path) as db:
            await seed(db)
            with caplog.at_level(logging.DEBUG, logger="rowform"):
                await db.fetch_all(sa.select(Author).limit(1))

        built = [r.message for r in caplog.records if "hydrator built:" in r.message]
        assert built
        assert "def _hydrate(rows):" in built[0]

    async def test_nothing_is_logged_above_debug(self, engine, caplog):
        """A library that chatters at INFO is a library people disable."""
        with caplog.at_level(logging.INFO, logger="rowform"):
            await engine.fetch_all(sa.select(Author))
        assert [r for r in caplog.records if r.name == "rowform"] == []


def by_id(n: int) -> sa.Select:
    return sa.select(Author).where(Author.id == n)


def uncacheable() -> sa.Select:
    """A statement SQLAlchemy gives no cache key: `inherit_cache = False`, as a
    hand-written construct or a type without `cache_ok` ends up."""

    class Uncacheable(sa.sql.expression.Select):
        inherit_cache = False

    stmt = sa.select(Author).where(Author.id > 0)
    stmt.__class__ = Uncacheable
    assert stmt._generate_cache_key() is None, "precondition: not cacheable"
    return stmt


@pytest.fixture
def statuses(engine):
    """What the statement cache did, per statement, as the observer is told."""
    seen: list[object] = []
    engine.observer = lambda sql, seconds, rows, cache: seen.append(cache)
    return seen


@pytest.mark.own_cache
class TestTheObserverIsToldWhatTheCacheDid:
    """In SQLAlchemy's own words (`CacheStats`, what `context.cache_hit` holds), so a
    span attribute means the same on a Core statement and a rowform one."""

    async def test_a_repeated_statement_misses_once(self, engine, statuses):
        for n in (1, 2, 3):
            await engine.fetch_all(by_id(n))
        assert statuses == [CacheStats.CACHE_MISS, CacheStats.CACHE_HIT, CacheStats.CACHE_HIT]

    async def test_a_write(self, engine, statuses):
        for n in (8101, 8102):
            await engine.execute(sa.insert(Author.__table__).values(id=n, name="a", active=True))
        assert statuses == [CacheStats.CACHE_MISS, CacheStats.CACHE_HIT]

    async def test_an_executemany(self, engine, statuses):
        sets = [{"id": 8201, "name": "a", "active": True}, {"id": 8202, "name": "b", "active": True}]
        await engine.execute(sa.insert(Author.__table__), sets)
        assert statuses == [CacheStats.CACHE_HIT], "seeding compiled this insert"

    async def test_a_stream(self, engine, statuses):
        for _ in range(2):
            assert [a async for a in engine.fetch_iter(sa.select(Author))]
        assert statuses == [CacheStats.CACHE_MISS, CacheStats.CACHE_HIT]

    async def test_inside_a_scope(self, engine, statuses):
        async with engine.begin() as conn:
            await conn.fetch_all(by_id(1))
            await conn.fetch_one(by_id(2))
            await conn.execute(by_id(3))
        assert statuses == [CacheStats.CACHE_MISS, CacheStats.CACHE_MISS, CacheStats.CACHE_HIT]

    async def test_writes_inside_a_scope(self, engine, statuses):
        sets = [{"id": 8301, "name": "a", "active": True}, {"id": 8304, "name": "b", "active": True}]
        async with engine.begin() as conn:
            for n in (8302, 8303):
                await conn.execute(sa.insert(Author.__table__).values(id=n, name="a", active=True))
            await conn.execute(sa.insert(Author.__table__), sets[:1])
            await conn.execute(sa.insert(Author.__table__), sets[1:] + [{**sets[0], "id": 8305}])
        # A list of one is a single execute, compiled apart from the executemany
        # seeding already compiled for this insert.
        assert statuses == [
            CacheStats.CACHE_MISS,
            CacheStats.CACHE_HIT,
            CacheStats.CACHE_MISS,
            CacheStats.CACHE_HIT,
        ]

    async def test_a_hoisted_query_is_looked_up_as_its_statement(self, engine, statuses):
        await engine.fetch_all(engine.prepare(sa.select(Author)))
        await engine.fetch_all(sa.select(Author))
        assert statuses == [CacheStats.CACHE_MISS, CacheStats.CACHE_HIT]


class TestAStatementWithNoCacheKey:
    """It is compiled, and its hydrator built, on every call. SQLAlchemy stays silent
    about it once `inherit_cache` or `cache_ok` is set to False, which is how a whole
    application's views went uncached unnoticed."""

    async def test_it_runs_warns_and_is_reported(self, engine, statuses):
        with pytest.warns(rf.UncacheableStatementWarning, match="no cache key") as caught:
            assert await engine.fetch_all(uncacheable())
        assert statuses == [CacheStats.NO_CACHE_KEY]
        assert caught[0].filename == __file__, "the warning must point at the caller"

    async def test_the_warning_can_be_made_an_error(self, engine):
        with warnings.catch_warnings():
            warnings.simplefilter("error", rf.UncacheableStatementWarning)
            with pytest.raises(rf.UncacheableStatementWarning):
                await engine.fetch_all(uncacheable())

    async def test_a_write_made_an_error_is_not_sent(self, engine):
        """The warning is raised before the cursor runs the statement, so a caller
        that catches it inside a transaction that then commits has written nothing."""

        class UncacheableInsert(sa.sql.expression.Insert):
            inherit_cache = False

        insert = sa.insert(Author.__table__).values(id=50, name="zed", active=True)
        insert.__class__ = UncacheableInsert
        with warnings.catch_warnings():
            warnings.simplefilter("error", rf.UncacheableStatementWarning)
            async with engine.begin() as conn:
                with pytest.raises(rf.UncacheableStatementWarning):
                    await conn.execute(insert)
        assert await engine.fetch_all(sa.select(Author.id).where(Author.id == 50)) == []

    async def test_preparing_it_yourself_is_the_deliberate_form(self, engine, statuses):
        """A statement meant to compile per call (a multi-row `VALUES`) says so by
        being prepared at the call, and does not warn; the observer still hears."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", rf.UncacheableStatementWarning)
            assert await engine.fetch_all(engine.prepare(uncacheable()))
        assert statuses == [CacheStats.NO_CACHE_KEY]
