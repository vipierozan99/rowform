"""`rf.Connection(db, conn)` — rowform's reads on a connection somebody else owns.

This is the payoff for giving up rowform's own pool (CLAUDE.md, goal 2), and
the thing an own pool structurally could not do: an application keeps its
`AsyncEngine`, its `AsyncSession` and its migrations, and adopts rowform one query
at a time. If these pass, `CLAUDE.md`'s goal 2 holds; if they fail, the checkout
cost bought nothing.

The claim under test is not "it runs" but "it is *the same transaction*": it sees
uncommitted writes, and it is rolled back with them.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import Author, Base, Book, create_all, drop_all, pg_url, sqlite_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

import rowform as rf


class Boom(Exception):
    pass


class OrmBase(DeclarativeBase):
    pass


class AuthorORM(OrmBase):
    """A stock ORM mapping over the *same* `Table` the rowform model declares —
    the shape of an application migrating one query at a time, and the only way
    to exercise `session.add()`, which rowform models do not support."""

    __table__ = Author.__table__


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
async def pair(request, tmp_path):
    """One `AsyncEngine`, wrapped — the shape a migrating application is in.

    All three drivers, because "the same transaction" is three different
    mechanisms underneath: psycopg's connection is transactional in its own
    right, sqlite gets an explicit BEGIN from `SqliteDriver.configure`, and
    asyncpg has none until `AsyncpgDriver.enter_transaction` puts it in one.
    Asserting the goal on sqlite alone is how the asyncpg case came to be written
    and stay broken — so naming psycopg here and then not running it was the same
    mistake one driver over.
    """
    if request.param == "sqlite":
        url = sqlite_url(str(tmp_path / "bind.sqlite3"))
    else:
        url = pg_url(request.getfixturevalue("pg_dsn"), request.param)
    sa_engine = create_async_engine(url)
    db = rf.Engine(sa_engine)
    await drop_all(db, Base.metadata)
    await create_all(db, Base.metadata)
    await db.execute(sa.insert(Author.__table__).values(id=1, name="ada", active=True))
    try:
        yield db, sa_engine
    finally:
        await sa_engine.dispose()


class TestOnAConnection:
    async def test_it_reads(self, pair):
        db, sa_engine = pair
        async with sa_engine.connect() as their:
            conn = rf.Connection(db, their)
            assert [a.name for a in await conn.fetch_all(sa.select(Author))] == ["ada"]

    async def test_it_sees_uncommitted_writes(self, pair):
        """SQLAlchemy writes, rowform reads, one transaction. Two connections
        could not do this, which is the whole point."""
        db, sa_engine = pair
        async with sa_engine.connect() as their, their.begin():
            await their.execute(sa.insert(Author.__table__).values(id=2, name="bo", active=True))
            rows = await rf.Connection(db, their).fetch_all(sa.select(Author))
            assert sorted(a.name for a in rows) == ["ada", "bo"]

    async def test_its_writes_roll_back_with_the_block(self, pair):
        db, sa_engine = pair
        with pytest.raises(Boom):
            async with sa_engine.connect() as their, their.begin():
                conn = rf.Connection(db, their)
                await conn.execute(sa.insert(Author.__table__).values(id=3, name="cy", active=True))
                assert len(await conn.fetch_all(sa.select(Author))) == 2
                raise Boom
        assert [a.name for a in await db.fetch_all(sa.select(Author))] == ["ada"]

    async def test_the_compat_track_works_on_it_too(self, pair):
        db, sa_engine = pair
        async with sa_engine.connect() as their:
            result = await rf.Connection(db, their).execute(sa.select(Author))
            assert [a.name for a in result.scalars().all()] == ["ada"]

    async def test_a_copy_of_the_engine_with_other_options_is_the_same_engine(self, pair):
        """`execution_options()` on the engine shares its pool and its events."""
        db, sa_engine = pair
        async with sa_engine.execution_options(compiled_cache={}).connect() as their:
            names = await rf.Connection(db, their).fetch_all(sa.select(Author.name))
        assert names == ["ada"]


class TestOnASession:
    async def test_it_joins_the_sessions_transaction(self, pair):
        db, sa_engine = pair
        Session = async_sessionmaker(sa_engine)
        async with Session() as session, session.begin():
            await session.execute(sa.insert(Author.__table__).values(id=4, name="di", active=True))
            conn = rf.Connection(db, await session.connection())
            rows = await conn.fetch_all(sa.select(Author))
            assert sorted(a.name for a in rows) == ["ada", "di"]

    async def test_a_pending_add_is_not_visible_until_it_is_flushed(self, pair):
        """rowform reads the connection under the session, not the session.

        So nothing it does triggers autoflush, and a `session.add()` still
        pending in the identity map is not in the database for rowform to find.
        `rf.Connection` documents the flush as the caller's; this pins both
        halves so the documented rule cannot quietly stop being true.
        """
        db, sa_engine = pair
        Session = async_sessionmaker(sa_engine)
        async with Session() as session, session.begin():
            session.add(AuthorORM(id=6, name="fran", active=True))
            conn = rf.Connection(db, await session.connection())
            before = await conn.fetch_all(sa.select(Author))
            assert [a.name for a in before] == ["ada"]

            await session.flush()
            after = await conn.fetch_all(sa.select(Author))
            assert sorted(a.name for a in after) == ["ada", "fran"]

    async def test_a_session_rollback_takes_rowforms_reads_with_it(self, pair):
        db, sa_engine = pair
        Session = async_sessionmaker(sa_engine)
        async with Session() as session:
            await session.execute(sa.insert(Author.__table__).values(id=5, name="eve", active=True))
            conn = rf.Connection(db, await session.connection())
            assert len(await conn.fetch_all(sa.select(Author))) == 2
            await session.rollback()
        assert [a.name for a in await db.fetch_all(sa.select(Author))] == ["ada"]

    async def test_a_session_over_several_engines_names_the_one(self, pair):
        """A session binding tables to different engines has no single connection:
        the caller asks it for the one to this engine, as SQLAlchemy spells it."""
        db, sa_engine = pair
        other = create_async_engine(sa_engine.url)
        try:
            Session = async_sessionmaker(binds={Author.__table__: sa_engine, Book.__table__: other})
            async with Session() as session, session.begin():
                await session.execute(
                    sa.insert(Author.__table__).values(id=5, name="eve", active=True)
                )
                mine = await session.connection(bind_arguments={"clause": Author.__table__})
                names = await rf.Connection(db, mine).fetch_all(
                    sa.select(Author.name).order_by(Author.id)
                )
                assert names == ["ada", "eve"], "the session's uncommitted write"
                theirs = await session.connection(bind_arguments={"clause": Book.__table__})
                with pytest.raises(rf.ConfigurationError, match="not from this rf.Engine's engine"):
                    rf.Connection(db, theirs)
        finally:
            await other.dispose()


class TestItRefusesAnotherEnginesConnection:
    async def test_one_with_the_same_url(self, pair):
        """Its cursor events are another engine's, so the observer and sqlite's
        cancel handling would never see rowform's statements on it."""
        db, sa_engine = pair
        other = create_async_engine(sa_engine.url)
        try:
            async with other.connect() as theirs:
                with pytest.raises(rf.ConfigurationError, match="not from this rf.Engine's engine"):
                    rf.Connection(db, theirs)
        finally:
            await other.dispose()

    async def test_one_that_only_shares_its_pool(self, pair):
        """A second engine handed the same pool fires none of the first's events."""
        db, sa_engine = pair
        other = create_async_engine(sa_engine.url, pool=sa_engine.sync_engine.pool)
        async with other.connect() as theirs:
            with pytest.raises(rf.ConfigurationError, match="not from this rf.Engine's engine"):
                rf.Connection(db, theirs)

    async def test_the_parent_of_the_copy_it_wraps(self, pair):
        """A copy's events are its own plus its parent's, not the other way round."""
        _, sa_engine = pair
        db = rf.Engine(sa_engine.execution_options(compiled_cache={}))
        async with sa_engine.connect() as theirs:
            with pytest.raises(rf.ConfigurationError, match="not from this rf.Engine's engine"):
                rf.Connection(db, theirs)
        async with db.sa_engine.execution_options(stream_results=False).connect() as copy:
            assert await rf.Connection(db, copy).fetch_all(sa.select(Author.name)) == ["ada"]

    async def test_one_from_another_driver(self, pg_dsn, pair, tmp_path):
        """Needs a real postgres for the other side; it skips with the rest of the
        postgres suite."""
        db, _ = pair
        other_url = (
            pg_url(pg_dsn)
            if db.dialect.name == "sqlite"
            else sqlite_url(str(tmp_path / "other.sqlite3"))
        )
        other = create_async_engine(other_url)
        try:
            async with other.connect() as theirs:
                with pytest.raises(rf.ConfigurationError, match="not from this rf.Engine's engine"):
                    rf.Connection(db, theirs)
        finally:
            await other.dispose()
