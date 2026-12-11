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
from conftest import Author, Base, seed, sqlite_db
from sqlalchemy.dialects import sqlite
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Mapped
from sqlalchemy.sql.expression import ColumnClause

import rowform as rf
from rowform.query import CoreQuery
from rowform.verify import verify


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


class Holding(sa.types.TypeDecorator):
    """State that is a type in one instance and not in another."""

    impl = sa.String
    cache_ok = True

    def __init__(self, held: object):
        super().__init__()
        self.kept = held


class Wrapped(sa.types.TypeDecorator):
    """A piece of SQLAlchemy kept ahead of the state that differs."""

    impl = sa.String
    cache_ok = True

    def __init__(self, label: str):
        super().__init__()
        self.functions = sa.func
        self.marker = label


class TestWhatItCatches:
    async def test_state_a_compile_hook_reads(self, db):
        assert await db.fetch_all(sa.select(Shifted(1)).select_from(Author.__table__).limit(1)) == [2]
        with pytest.raises(rf.CacheMismatchError, match=r"the cached SQL is\nSELECT \(id \+ 1\)"):
            await db.fetch_all(sa.select(Shifted(5)).select_from(Author.__table__).limit(1))

    async def test_a_bind_parameter_created_while_compiling(self, db):
        assert await db.fetch_all(sa.select(Bound(1))) == [1]
        with pytest.raises(rf.CacheMismatchError, match="'bound' would be sent as 1, not 2"):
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


class Typed(ColumnClause):
    """Binds the same value under a type its state picks, out of the key's sight."""

    inherit_cache = True

    def __init__(self, as_text: bool):
        super().__init__("typed", sa.Integer())
        self.as_text = as_text


@compiles(Typed)
def _typed(element, compiler, **kw):
    type_ = sa.String() if element.as_text else sa.Integer()
    return compiler.process(sa.bindparam("typed", 1, type_=type_), **kw)


class Sized(sa.types.TypeDecorator):
    """The difference is one level down, in the type it decorates."""

    impl = sa.String
    cache_ok = True

    def __init__(self, size: int):
        super().__init__(length=size)


class Unequatable:
    """Application state whose `==` raises, as a numpy array's truth value does."""

    def __init__(self, label: str):
        self.label = label

    def __eq__(self, other):
        raise ValueError("ambiguous")

    __hash__ = object.__hash__

    def __repr__(self):
        return f"Unequatable({self.label!r})"


class Opaque(sa.types.TypeDecorator):
    impl = sa.String
    cache_ok = True

    def __init__(self, label: str):
        super().__init__()
        self.state = Unequatable(label)


class TestHowItReports:
    """Each kind of difference names itself, so the message says where to look."""

    async def test_a_bind_type_of_another_class(self, db):
        assert await db.fetch_all(sa.select(Typed(False))) == [1]
        with pytest.raises(rf.CacheMismatchError, match="class: Integer against String"):
            await db.fetch_all(sa.select(Typed(True)))

    async def test_a_difference_inside_the_decorated_type(self, db):
        def names(size: int) -> sa.Select:
            return sa.select(sa.type_coerce(Author.name, Sized(size))).where(Author.id == 1)

        assert await db.fetch_all(names(5)) == ["ada"]
        with pytest.raises(rf.CacheMismatchError, match=r"impl\.`length`: 5 against 9"):
            await db.fetch_all(names(9))

    async def test_state_whose_equality_raises_is_a_difference(self, db):
        """Not the application's `ValueError`: state that cannot be compared is
        reported as differing, which is what a reader of the failure needs."""

        def names(label: str) -> sa.Select:
            return sa.select(sa.type_coerce(Author.name, Opaque(label))).where(Author.id == 1)

        assert await db.fetch_all(names("a")) == ["ada"]
        with pytest.raises(rf.CacheMismatchError, match="Unequatable"):
            await db.fetch_all(names("a"))

    async def test_a_type_against_a_value(self, db):
        def names(held: object) -> sa.Select:
            return sa.select(sa.type_coerce(Author.name, Holding(held))).where(Author.id == 1)

        assert await db.fetch_all(names(sa.Integer())) == ["ada"]
        with pytest.raises(rf.CacheMismatchError, match=r"`kept`: Integer\(\) against None"):
            await db.fetch_all(names(None))
        with pytest.raises(rf.CacheMismatchError, match=r"`kept`: None against Integer\(\)"):
            await db.fetch_all(names(None).where(Author.id > 0))
            await db.fetch_all(names(sa.Integer()).where(Author.id > 0))

    async def test_sqlalchemys_own_state_is_passed_over_not_stopped_at(self, db):
        def names(label: str) -> sa.Select:
            return sa.select(sa.type_coerce(Author.name, Wrapped(label))).where(Author.id == 1)

        assert await db.fetch_all(names("a")) == ["ada"]
        with pytest.raises(rf.CacheMismatchError, match="`marker`: 'a' against 'b'"):
            await db.fetch_all(names("b"))

    def test_rows_planned_another_way(self):
        """The plan is in the engine's key (`models_selected`), so only a direct call
        reaches this: two statements with one SQL whose rows mean different things."""
        dialect = sqlite.dialect()
        undeclared = sa.select(sa.select(Author).subquery("s"))
        declared_sub = sa.select(Author).subquery("s")
        rf.alias(Author, of=declared_sub)
        declared = sa.select(declared_sub)
        cached, fresh = CoreQuery(undeclared, dialect), CoreQuery(declared, dialect)
        assert cached.sql == fresh.sql
        with pytest.raises(rf.CacheMismatchError, match="cached rows"):
            verify(cached, fresh, declared._generate_cache_key())

        class Writer(Base):
            __table__ = sa.select(Author).subquery("s")
            id: Mapped[int]
            name: Mapped[str]
            active: Mapped[bool]

        other = CoreQuery(sa.select(Writer), dialect)
        assert other.sql == fresh.sql
        with pytest.raises(rf.CacheMismatchError, match="cached rows are <Plan Writer \\(unwrapped\\)>"):
            verify(other, fresh, declared._generate_cache_key())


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
