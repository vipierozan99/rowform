"""`partial=True`: a model over some of a table's columns selects only those."""

from __future__ import annotations

import pickle  # noqa: S403 -- round-trips its own bytes

import pytest
import sqlalchemy as sa
from conftest import create_all, drop_all
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped
from sqlalchemy.sql.visitors import cloned_traverse

import rowform as rf

metadata = sa.MetaData()


class PartialBase(rf.Base):
    metadata = metadata


class User(PartialBase):
    __tablename__ = "pm_users"
    id: Mapped[int] = rf.mapped_column(primary_key=True)
    name: Mapped[str]
    salary: Mapped[str]
    metadata_: Mapped[str | None] = rf.mapped_column("metadata")
    manager_id: Mapped[int | None] = rf.mapped_column(sa.ForeignKey("pm_users.id"))


class Brief(PartialBase, partial=True):
    """Declared out of table order, with a renamed column."""

    __table__ = User.__table__
    name: Mapped[str]
    id: Mapped[int]
    note: Mapped[str | None] = rf.mapped_column("metadata")


class Post(PartialBase):
    __tablename__ = "pm_posts"
    id: Mapped[int] = rf.mapped_column(primary_key=True)
    user_id: Mapped[int | None] = rf.mapped_column(sa.ForeignKey("pm_users.id"))


ann_row = {"id": 1, "name": "ann", "salary": "x", "metadata_": "m", "manager_id": None}
bob_row = {"id": 2, "name": "bob", "salary": "y", "metadata_": None, "manager_id": 1}
ANN = Brief(name="ann", id=1, note="m")
BOB = Brief(name="bob", id=2, note=None)


@pytest.fixture
async def db(engine):
    await drop_all(engine, metadata)
    await create_all(engine, metadata)
    await engine.execute(sa.insert(User.__table__), [ann_row, bob_row])
    await engine.execute(sa.insert(Post), [{"id": 1, "user_id": 1}, {"id": 2, "user_id": None}])
    yield engine
    await drop_all(engine, metadata)


def selected(statement) -> list[str]:
    return [column.name for column in statement.selected_columns]


class TestDeclaration:
    def test_only_the_declared_columns_are_selected(self):
        assert selected(sa.select(Brief)) == ["name", "id", "metadata"]
        assert "salary" not in str(sa.select(Brief))

    def test_the_table_keeps_every_column(self):
        assert Brief.__table__ is User.__table__
        sa.select(Brief)
        assert len(User.__table__.c) == len(selected(sa.select(User))) == 5

    def test_the_undeclared_columns_are_not_fields(self):
        with pytest.raises(AttributeError):
            _ = Brief.salary  # pyright: ignore[reportAttributeAccessIssue]

    def test_without_it_the_error_names_it(self):
        with pytest.raises(rf.DeclarationError, match=r"does not declare .*partial=True"):

            class _Forgot(PartialBase):
                __table__ = User.__table__
                id: Mapped[int]

    def test_a_column_the_table_lacks_is_still_refused(self):
        with pytest.raises(rf.DeclarationError, match="no column 'nope'"):

            class _Wrong(PartialBase, partial=True):
                __table__ = User.__table__
                nope: Mapped[int]

    def test_a_model_that_creates_its_table_is_refused(self):
        with pytest.raises(rf.DeclarationError, match="existing Table or view"):

            class _Creates(PartialBase, partial=True):
                __tablename__ = "pm_creates"
                id: Mapped[int] = rf.mapped_column(primary_key=True)

        assert "pm_creates" not in metadata.tables

    def test_a_subquery_is_refused(self):
        with pytest.raises(rf.DeclarationError, match="existing Table or view"):

            class _Over(PartialBase, partial=True):
                __table__ = sa.select(User).subquery()
                id: Mapped[int]

    def test_dataclass_options_and_a_mixin(self):
        class Named(PartialBase):
            name: Mapped[str]

        class Keyed(Named, partial=True, kw_only=True):
            __table__ = User.__table__
            id: Mapped[int]

        assert selected(sa.select(Keyed)) == ["name", "id"]
        with pytest.raises(TypeError, match="positional"):
            Keyed("a", 1)  # pyright: ignore[reportCallIssue]

    def test_slots(self):
        class Slotted(PartialBase, partial=True, slots=True):
            __table__ = User.__table__
            id: Mapped[int]

        assert selected(sa.select(Slotted)) == ["id"]
        assert not hasattr(Slotted(id=1), "__dict__")

    def test_over_a_view(self):
        names = rf.view("pm_names", sa.MetaData(), sa.select(User.id, User.name))

        class JustName(PartialBase, partial=True):
            __table__ = names
            name: Mapped[str]

        assert selected(sa.select(JustName)) == ["name"]


class TestReads:
    async def test_rows(self, db):
        assert await db.fetch_all(sa.select(Brief).order_by(Brief.id)) == [ANN, BOB]

    async def test_an_undeclared_column_filters_through_the_full_model(self, db):
        assert await db.fetch_all(sa.select(Brief).where(User.salary == "y")) == [BOB]

    async def test_full_and_partial_alternate_in_the_statement_cache(self, db):
        for _ in range(2):
            full = await db.fetch_one(sa.select(User).where(User.id == 1))
            assert full.salary == "x"
            assert await db.fetch_one(sa.select(Brief).where(User.id == 1)) == ANN

    async def test_beside_the_full_model(self, db):
        ((full, brief),) = await db.fetch_all(sa.select(User, Brief).where(User.id == 2))
        assert (full.salary, brief) == ("y", BOB)

    async def test_an_outer_join_with_no_match_is_none(self, db):
        statement = sa.select(Post, Brief).outerjoin(Brief).order_by(Post.id)
        rows = await db.fetch_all(statement)
        assert [brief for _, brief in rows] == [ANN, None]

    async def test_an_alias(self, db):
        boss = rf.alias(Brief, "boss")
        statement = (
            sa.select(Brief, boss).outerjoin(boss, boss.id == User.manager_id).order_by(Brief.id)
        )
        assert await db.fetch_all(statement) == [(ANN, None), (BOB, ANN)]

    @pytest.mark.parametrize("widen", ["alias", "pickle"])
    async def test_what_core_widens_is_refused(self, db, widen):
        """Core rebuilds the clause whole, undeclared columns included."""
        statement = (
            sa.select(sa.alias(Brief))
            if widen == "alias"
            else pickle.loads(pickle.dumps(sa.select(Brief)))  # noqa: S301 -- its own bytes
        )
        with pytest.raises(rf.PlanError, match="every column of Brief"):
            await db.fetch_all(statement)

    @pytest.mark.parametrize(
        "source", [Brief, rf.alias(Brief), rf.alias(Brief, of=sa.select(Brief).subquery())]
    )
    def test_a_copied_statement_is_still_partial(self, source):
        statement = sa.select(source).where(source.id == sa.bindparam("x"))
        for copy in (statement.params(x=1), cloned_traverse(statement, {}, {})):
            assert str(copy) == str(statement)
            (entity,) = rf.plan(copy).entities
            assert entity[1] is Brief

    async def test_a_subquery_and_a_cte(self, db):
        for source in (sa.select(Brief).subquery(), sa.select(Brief).cte()):
            newest = rf.alias(Brief, of=source)
            assert await db.fetch_all(sa.select(newest).order_by(newest.id)) == [ANN, BOB]

    async def test_streamed(self, db):
        rows = [row async for row in db.fetch_iter(sa.select(Brief).order_by(Brief.id))]
        assert rows == [ANN, BOB]

    async def test_a_stock_session_gets_the_same_columns(self, db):
        async with AsyncSession(db.sa_engine) as session:
            rows = (await session.execute(sa.select(Brief).order_by(Brief.id))).all()
        assert [tuple(row) for row in rows] == [("ann", 1, "m"), ("bob", 2, None)]


class TestWrites:
    async def test_returning_from_a_write_through_the_full_model(self, db):
        new = {"id": 3, "name": "cy", "salary": "z"}
        cy = Brief(name="cy", id=3, note=None)
        assert await db.fetch_all(sa.insert(User).values(new).returning(Brief)) == [cy]
        changed = sa.update(User).where(User.id == 3).values(salary="w").returning(Brief)
        assert await db.fetch_all(changed) == [cy]
        gone = sa.delete(User).where(User.id == 3).returning(Brief)
        assert await db.fetch_all(gone) == [cy]

    async def test_a_write_through_it_is_a_write_to_the_table(self, db):
        """Every column, in `values()` and in an executemany: Core would silently drop a
        key it did not find."""
        await db.execute(sa.insert(Brief).values(id=4, name="d", salary="p"))
        await db.execute(sa.insert(Brief), [{"id": 5, "name": "e", "salary": "q"}])
        written = sa.select(User.salary).where(User.id > 3).order_by(User.id)
        assert await db.fetch_all(written) == ["p", "q"]
