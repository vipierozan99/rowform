"""rowform's plans follow SQLAlchemy's compiled cache, and go when it evicts.

A plan is kept per compiled statement Core cached, held weakly, so Core's own
`query_cache_size` bounds it: an application whose statements vary in *shape* per
request does not grow a cache of rowform's beside Core's.

Note what does *not* grow it: `Author.id.in_([...])` compiles to a single
expanding placeholder, so every list length shares one key. The shape that grows
is a varying number of clauses, which is what these tests build.
"""

from __future__ import annotations

import gc

import pytest
import sqlalchemy as sa
from conftest import Author, seed, sqlite_db
from sqlalchemy.orm import Mapped

import rowform

# These assert cache hits, which mutmut's rerun cannot keep (`own_cache`).
pytestmark = pytest.mark.own_cache


def varied(n: int) -> sa.Select:
    """A statement whose structure — and so whose cache key — differs per `n`."""
    return sa.select(Author).where(*[Author.id != i for i in range(n)])


@pytest.fixture
async def db(sqlite_path):
    """A freshly-opened engine, so counts start from zero and are exact."""
    async with sqlite_db(sqlite_path, query_cache_size=8) as engine:
        await seed(engine)
        engine._plans.clear()  # seeding plans statements of its own
        yield engine


class TestBounding:
    async def test_it_stops_growing_with_cores_cache(self, db):
        for n in range(1, 40):
            await db.fetch_all(varied(n))
        gc.collect()
        # Core's LRU cache prunes past half again its size, not at it.
        assert db.cached_statements <= 12

    async def test_results_stay_correct_across_eviction(self, db):
        """An evicted statement is planned again; it must not come back wrong."""
        expected = [a.id for a in await db.fetch_all(sa.select(Author))]
        for n in range(1, 30):
            await db.fetch_all(varied(n))
        gc.collect()
        assert [a.id for a in await db.fetch_all(sa.select(Author))] == expected

    async def test_an_expanding_in_shares_one_entry(self, db):
        """Worth pinning: the obvious "dynamic statement" is not one."""
        for n in range(1, 20):
            await db.fetch_all(sa.select(Author).where(Author.id.in_(list(range(n)))))
        assert db.cached_statements == 1

    async def test_a_hoisted_query_shares_its_statements_entry(self, db):
        hoisted = db.prepare(sa.select(Author))
        for _ in range(5):
            await db.fetch_all(hoisted)
        await db.fetch_all(sa.select(Author))
        assert db.cached_statements == 1

    async def test_a_repeated_statement_reuses_its_entry(self, db):
        for _ in range(10):
            await db.fetch_all(sa.select(Author).where(Author.id > 1))
        assert db.cached_statements == 1


@pytest.mark.filterwarnings("ignore::rowform.UncacheableStatementWarning")
class TestUncacheableStatements:
    """SQLAlchemy declines to cache some constructs, and says so by returning no
    cache key at all. Those must still run.

    `postgresql.insert()` sets `inherit_cache = False`, so *every* ON CONFLICT
    upsert lands here.
    """

    @staticmethod
    def uncacheable() -> sa.Select:
        class Uncacheable(sa.sql.expression.Select):
            inherit_cache = False

        stmt = sa.select(Author).where(Author.id > 0)
        stmt.__class__ = Uncacheable
        assert stmt._generate_cache_key() is None, "precondition: not cacheable"
        return stmt

    async def test_a_statement_with_no_cache_key_still_runs(self, db):
        assert await db.fetch_all(self.uncacheable()), "it must still return its rows"

    async def test_an_uncacheable_statement_is_not_kept(self, db):
        for _ in range(3):
            await db.fetch_all(self.uncacheable())
        gc.collect()
        assert db.cached_statements == 0, "a keyless statement must not stay planned"


class TestValuesSetWithParams:
    """SQLAlchemy keeps what `.params()` collected beside the cache key rather
    than in the statement's bind parameters; a bind that reads only the latter
    finds no value."""

    def floor(self) -> sa.Select:
        return sa.select(Author.id).where(Author.id > sa.bindparam("floor")).order_by(Author.id)

    async def test_they_reach_a_cached_statement(self, engine):
        assert await engine.fetch_all(self.floor().params(floor=2)) == [3, 4]
        assert await engine.fetch_all(self.floor().params(floor=3)) == [4]

    async def test_they_reach_a_hoisted_query(self, engine):
        hoisted = engine.prepare(self.floor().params(floor=2))
        assert await engine.fetch_all(hoisted) == [3, 4]

    async def test_an_argument_at_the_call_wins(self, engine):
        assert await engine.fetch_all(self.floor().params(floor=3), floor=0) == [1, 2, 3, 4]


class TestTheFloorIsWhereCacheKeysStoppedColliding:
    """Why `sqlalchemy>=2.1.9`. Statements that share a cache key share compiled
    SQL, so each of these ran the other statement's SQL on an earlier release."""

    T = sa.table("t", sa.column("id", sa.Integer), sa.column("x", sa.Integer))
    U = sa.table("u", sa.column("id", sa.Integer))

    @staticmethod
    def key(stmt: sa.Select) -> object:
        return stmt._generate_cache_key().key

    def test_for_update_key_share(self):
        plain = sa.select(self.T).with_for_update()
        assert self.key(plain) != self.key(sa.select(self.T).with_for_update(key_share=True))

    def test_in_with_a_none_among_the_values(self):
        """An expanding IN is one entry whatever its length, `None` included."""
        two = sa.select(self.T).where(self.T.c.x.in_([1, None]))
        three = sa.select(self.T).where(self.T.c.x.in_([1, 2, None]))
        assert self.key(two) == self.key(three)

    def test_correlate_none(self):
        def inner() -> sa.Select:
            return sa.select(self.U.c.id).where(self.U.c.id == self.T.c.id)

        correlated = sa.select(self.T.c.id, inner().scalar_subquery())
        uncorrelated = sa.select(self.T.c.id, inner().correlate(None).scalar_subquery())
        assert self.key(correlated) != self.key(uncorrelated)


class _Shadow(rowform.Base):
    """Author's columns under another class: what a second model over one view is."""

    metadata = sa.MetaData()
    __tablename__ = "t_shadow"

    id: Mapped[int] = rowform.mapped_column(primary_key=True)
    name: Mapped[str]
    active: Mapped[bool]


def authors() -> sa.Subquery:
    return sa.select(Author).subquery("recent")


class TestTheDeclaredModelIsInTheCacheKey:
    """`alias(Model, of=subquery)` annotates the subquery, which SQLAlchemy's cache key
    includes: plans are kept per key, so statements that differ only in the model
    must not share one.
    """

    async def test_a_declared_subquery_after_an_undeclared_one(self, engine):
        plain = await engine.fetch_all(sa.select(authors()).order_by("id"))
        declared = await engine.fetch_all(
            sa.select(rowform.alias(Author, of=authors())).order_by("id")
        )
        assert isinstance(plain[0], tuple)
        assert isinstance(declared[0], Author), "hydrated with the undeclared plan"

    async def test_an_undeclared_subquery_after_a_declared_one(self, engine):
        declared = await engine.fetch_all(
            sa.select(rowform.alias(Author, of=authors())).order_by("id")
        )
        plain = await engine.fetch_all(sa.select(authors()).order_by("id"))
        assert isinstance(declared[0], Author)
        assert isinstance(plain[0], tuple), "hydrated with the declared plan"

    async def test_two_models_declared_over_the_same_subquery(self, engine):
        first = await engine.fetch_all(sa.select(rowform.alias(Author, of=authors())))
        second = await engine.fetch_all(sa.select(rowform.alias(_Shadow, of=authors())))
        assert type(first[0]) is Author
        assert type(second[0]) is _Shadow
