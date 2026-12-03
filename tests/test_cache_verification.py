"""`rf.Engine(engine, verify_cache=True)`: every cache hit is checked against a
fresh compile of the statement that hit.

SQLAlchemy's cache key is structural, and a hit reuses the first statement's SQL,
bind handling and row decoding. Anything that decides those and is not in the key
is therefore taken from whichever statement ran first, silently. The faults are in
the application's own constructs and types, so no cache can repair them; this
makes a test suite fail on them instead.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import Author, seed, sqlite_db
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.expression import ColumnClause

import rowform as rf


@pytest.fixture
async def db(sqlite_path):
    async with sqlite_db(sqlite_path, verify_cache=True) as engine:
        await seed(engine)
        yield engine


class Shifted(ColumnClause):
    """Claims its parent's key describes it while carrying state a compile hook
    reads: `inherit_cache = True` on a subclass that adds state."""

    inherit_cache = True

    def __init__(self, by: int):
        super().__init__("id", sa.Integer())
        self.by = by


@compiles(Shifted)
def _shifted(element, compiler, **kw):
    return f"(id + {element.by})"


class Bound(ColumnClause):
    """Creates its bind parameter inside the compile hook, where the cache key
    never sees the value."""

    inherit_cache = True

    def __init__(self, value: int):
        super().__init__("bound", sa.Integer())
        self.value = value


@compiles(Bound)
def _bound(element, compiler, **kw):
    return compiler.process(sa.bindparam("bound", element.value, type_=sa.Integer()), **kw)


class Prefixed(sa.types.TypeDecorator):
    """`cache_ok = True` with state the key does not hold: the key is built from the
    attributes named like `__init__`'s parameters, and this one is stored elsewhere."""

    impl = sa.String
    cache_ok = True

    def __init__(self, prefix: str):
        super().__init__()
        self.marker = prefix

    def process_bind_param(self, value, dialect):
        return f"{self.marker}{value}"

    def process_result_value(self, value, dialect):
        return f"{self.marker}{value}"


class TestWhatItCatches:
    async def test_state_a_compile_hook_reads(self, db):
        assert await db.fetch_all(sa.select(Shifted(1)).select_from(Author.__table__).limit(1)) == [2]
        with pytest.raises(rf.CacheMismatchError, match=r"\(id \+ 5\)"):
            await db.fetch_all(sa.select(Shifted(5)).select_from(Author.__table__).limit(1))

    async def test_a_bind_parameter_created_while_compiling(self, db):
        assert await db.fetch_all(sa.select(Bound(1))) == [1]
        with pytest.raises(rf.CacheMismatchError, match="bound"):
            await db.fetch_all(sa.select(Bound(2)))

    async def test_type_state_that_decides_a_bound_value(self, db):
        def named(prefix: str) -> sa.Select:
            return sa.select(Author.id).where(Author.name == sa.literal("da", Prefixed(prefix)))

        assert await db.fetch_all(named("a")) == [1]
        with pytest.raises(rf.CacheMismatchError, match="marker"):
            await db.fetch_all(named("x"))

    async def test_type_state_that_decides_a_row_value(self, db):
        def names(prefix: str) -> sa.Select:
            return sa.select(sa.type_coerce(Author.name, Prefixed(prefix))).where(Author.id == 1)

        assert await db.fetch_all(names("a-")) == ["a-ada"]
        with pytest.raises(rf.CacheMismatchError, match="marker"):
            await db.fetch_all(names("b-"))


class TestWhatItLeavesAlone:
    async def test_sound_statements(self, db):
        for n in (1, 2, 3):
            assert [a.id for a in await db.fetch_all(sa.select(Author).where(Author.id == n))] == [n]
        for ids in ([1], [1, 2], [1, 2, 3]):
            assert len(await db.fetch_all(sa.select(Author).where(Author.id.in_(ids)))) == len(ids)
        for n in (9001, 9002):
            await db.execute(sa.insert(Author.__table__).values(id=n, name="n", active=True))
            await db.execute(sa.insert(Author.__table__), [{"id": n + 10, "name": "m", "active": True}])

    async def test_equal_type_state_in_separate_instances(self, db):
        """A type built per statement is a new object each time; equal state is equal."""
        for _ in range(2):
            stmt = sa.select(sa.type_coerce(Author.name, Prefixed("a-"))).where(Author.id == 1)
            assert await db.fetch_all(stmt) == ["a-ada"]

    @pytest.mark.own_cache
    async def test_it_is_off_unless_asked_for(self, engine):
        """The hazard itself, unverified: the second statement runs the first's SQL."""
        first = sa.select(Shifted(1)).select_from(Author.__table__).limit(1)
        second = sa.select(Shifted(5)).select_from(Author.__table__).limit(1)
        assert await engine.fetch_all(first) == await engine.fetch_all(second)
