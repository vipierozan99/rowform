"""`rf.row()`: selected columns into a class that is not a model."""

from __future__ import annotations

import dataclasses
import pickle  # noqa: S403 -- round-trips its own bytes
from typing import NamedTuple

import pytest
import sqlalchemy as sa
from conftest import create_all, drop_all
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.sql.visitors import cloned_traverse

import rowform as rf

metadata = sa.MetaData()


class RowBase(rf.Base):
    metadata = metadata


class User(RowBase):
    __tablename__ = "rw_users"
    id: Mapped[int] = rf.mapped_column(primary_key=True)
    name: Mapped[str]


class Name(RowBase, partial=True):
    __table__ = User.__table__
    name: Mapped[str]


class Post(RowBase):
    __tablename__ = "rw_posts"
    id: Mapped[int] = rf.mapped_column(primary_key=True)
    user_id: Mapped[int] = rf.mapped_column(sa.ForeignKey("rw_users.id"))


@dataclasses.dataclass(frozen=True, slots=True)
class Summary:
    name: str
    posts: int


@dataclasses.dataclass
class Other:
    name: str
    posts: int


@dataclasses.dataclass
class WithPost:
    user: User
    post: Post | None
    doubled: int = 0


class Pair(NamedTuple):
    a: int
    b: str


ANN, BOB = User(id=1, name="ann"), User(id=2, name="bob")
POSTS = [Post(id=10, user_id=1), Post(id=11, user_id=1)]


@pytest.fixture
async def db(engine):
    await drop_all(engine, metadata)
    await create_all(engine, metadata)
    await engine.execute(sa.insert(User), [dataclasses.asdict(u) for u in (ANN, BOB)])
    await engine.execute(sa.insert(Post), [dataclasses.asdict(p) for p in POSTS])
    yield engine
    await drop_all(engine, metadata)


def summaries(cls: type = Summary):
    return (
        sa
        .select(rf.row(cls, User.name, sa.func.count(Post.id)))
        .outerjoin(Post)
        .group_by(User.name)
        .order_by(User.name)
    )


class TestReads:
    async def test_an_aggregate(self, db):
        assert await db.fetch_all(summaries()) == [Summary("ann", 2), Summary("bob", 0)]
        assert await db.fetch_one(summaries()) == Summary("ann", 2)

    async def test_the_sql_is_that_of_the_columns(self, db):
        plain = (
            sa
            .select(User.name, sa.func.count(Post.id))
            .outerjoin(Post)
            .group_by(User.name)
            .order_by(User.name)
        )
        assert str(summaries()) == str(plain)

    async def test_two_classes_over_the_same_columns(self, db):
        for _ in range(2):
            assert type(await db.fetch_one(summaries())) is Summary
            assert type(await db.fetch_one(summaries(Other))) is Other

    async def test_one_shape_however_often_it_is_built(self, db):
        await db.fetch_all(summaries())
        before = db.cached_statements
        await db.fetch_all(summaries())
        assert db.cached_statements == before

    async def test_models_as_arguments(self, db):
        statement = (
            sa
            .select(rf.row(WithPost, User, Post, User.id * 2))
            .outerjoin(Post)
            .order_by(User.id, Post.id)
        )
        assert await db.fetch_all(statement) == [
            WithPost(ANN, POSTS[0], 2),
            WithPost(ANN, POSTS[1], 2),
            WithPost(BOB, None, 4),
        ]

    async def test_a_partial_model_and_an_alias_as_arguments(self, db):
        other = rf.alias(User, "other")
        statement = (
            sa
            .select(rf.row(WithPost, Name, other))
            .join(other, other.id == User.id + 1)
            .order_by(User.id)
        )
        assert await db.fetch_all(statement) == [WithPost(Name(name="ann"), BOB)]

    async def test_beside_other_things(self, db):
        statement = sa.select(
            User.id, rf.row(Pair, User.id, User.name), User, rf.row(Pair, 7, User.name)
        ).where(User.id == 1)
        assert await db.fetch_all(statement) == [(1, Pair(1, "ann"), ANN, Pair(7, "ann"))]

    async def test_a_text_argument(self, db):
        statement = sa.select(rf.row(Pair, sa.text("5"), User.name)).where(User.id == 1)
        assert await db.fetch_all(statement) == [Pair(5, "ann")]

    async def test_execute_stream_and_fetch_iter(self, db):
        want = [Summary("ann", 2), Summary("bob", 0)]
        result = await db.execute(summaries())
        assert list(result.keys()) == ["Summary"]
        assert result.scalars().all() == want
        assert [row async for row in db.fetch_iter(summaries())] == want
        async with db.connect() as conn:
            assert await (await conn.stream(summaries())).scalars().all() == want

    async def test_returning(self, db):
        new = sa.insert(User).values(id=3, name="cy").returning(rf.row(Pair, User.id, User.name))
        assert await db.fetch_all(new) == [Pair(3, "cy")]
        gone = sa.delete(User).where(User.id == 3).returning(rf.row(Pair, User.id, User.name))
        assert await db.fetch_all(gone) == [Pair(3, "cy")]

    async def test_a_stock_session_gets_the_columns(self, db):
        async with AsyncSession(db.sa_engine) as session:
            rows = (await session.execute(summaries())).all()
        assert [tuple(row) for row in rows] == [("ann", 2), ("bob", 0)]

    async def test_as_a_subquery_it_is_its_columns(self, db):
        inner = sa.select(rf.row(Summary, User.name, User.id.label("n"))).subquery()
        statement = sa.select(inner.c.name).where(inner.c.n == 2)
        assert await db.fetch_all(statement) == ["bob"]


class TestThePlan:
    def test_repr(self):
        statement = sa.select(rf.row(WithPost, User, Post), User.id).outerjoin(Post)
        assert repr(rf.plan(statement)) == "<Plan WithPost(User, Post|None), Integer>"

    @pytest.mark.parametrize(
        "copy",
        [
            lambda statement: pickle.loads(pickle.dumps(statement)),  # noqa: S301
            lambda statement: cloned_traverse(statement, {}, {}),
            lambda statement: statement.params(x=1),
        ],
        ids=["pickle", "clone", "params"],
    )
    def test_a_copied_statement_keeps_it(self, copy):
        assert repr(rf.plan(copy(summaries()))) == repr(rf.plan(summaries()))


class TestRefused:
    async def test_a_wrong_count_fails_with_no_rows_too(self, db):
        statement = sa.select(rf.row(Summary, User.name)).where(sa.false())  # pyright: ignore[reportArgumentType, reportCallIssue]
        with pytest.raises(rf.PlanError, match=r"row\(Summary.* 1 positional.*'posts'"):
            await db.fetch_all(statement)

    def test_a_subquery_is_as_many_arguments_as_it_has_columns(self):
        both = sa.select(User.id, User.name).subquery()
        ((_, cls, arguments),) = rf.plan(sa.select(rf.row(Pair, both))).entities  # pyright: ignore
        assert (cls, len(arguments)) == (Pair, 2)
        with pytest.raises(rf.PlanError, match="3 positional"):
            rf.plan(sa.select(rf.row(Pair, both, User.id)))  # pyright: ignore

    def test_a_function(self):
        """One made per call would be a new cache key per call."""
        with pytest.raises(rf.DeclarationError, match="needs a class"):
            rf.row(lambda name: name, User.name)

    def test_no_columns(self):
        with pytest.raises(rf.DeclarationError, match="at least one"):
            rf.row(Summary)  # pyright: ignore[reportCallIssue, reportArgumentType]

    def test_a_row_in_a_row(self):
        with pytest.raises(rf.DeclarationError, match="another row"):
            rf.row(WithPost, rf.row(Pair, User.id, User.name), Post)  # pyright: ignore

    async def test_an_orm_class_as_an_argument(self, db):
        class OrmBase(DeclarativeBase):
            pass

        class OrmUser(OrmBase):
            __tablename__ = "rw_users"
            id: Mapped[int] = mapped_column(primary_key=True)

        with pytest.raises(rf.PlanError, match="OrmUser is an ORM class"):
            await db.fetch_all(sa.select(rf.row(WithPost, OrmUser, Post)))  # pyright: ignore
