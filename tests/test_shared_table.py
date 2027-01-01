"""Several models over one from clause: the class selected is the class returned.

`A` and `B` sit over one `Table` neither declared, `Owner` declares its table and
`Guest` sits over it. Declaration order never decides.
"""

from __future__ import annotations

import pickle  # noqa: S403 -- round-trips its own bytes

import pytest
import sqlalchemy as sa
from conftest import create_all, drop_all
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped

import rowform as rf

metadata = sa.MetaData()
plain = sa.Table(
    "st_plain",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String, nullable=False),
)


class SharedBase(rf.Base):
    metadata = metadata


class A(SharedBase):
    __table__ = plain
    id: Mapped[int]
    name: Mapped[str]


class B(SharedBase):
    __table__ = plain
    name: Mapped[str]
    id: Mapped[int]


class Owner(SharedBase):
    __tablename__ = "st_owned"
    id: Mapped[int] = rf.mapped_column(primary_key=True)
    plain_id: Mapped[int] = rf.mapped_column(sa.ForeignKey("st_plain.id"))


class Guest(SharedBase):
    __table__ = Owner.__table__
    id: Mapped[int]
    plain_id: Mapped[int]


PLAIN = [{"id": 1, "name": "x"}, {"id": 2, "name": "y"}]
OWNED = [{"id": 10, "plain_id": 1}]


@pytest.fixture
async def db(engine):
    await drop_all(engine, metadata)
    await create_all(engine, metadata)
    await engine.execute(sa.insert(plain), PLAIN)
    await engine.execute(sa.insert(Owner), OWNED)
    yield engine
    await drop_all(engine, metadata)


def entities(statement):
    return [
        (e[1].__name__, e[3]) if e[0] == "model" else "column" for e in rf.plan(statement).entities
    ]


class TestSelecting:
    async def test_each_model_gets_its_own_rows_from_one_engine(self, db):
        """Interleaved and repeated, so each also reads through the other's caches."""
        for _ in range(2):
            for model in (A, B):
                rows = await db.fetch_all(sa.select(model).order_by(model.id))
                assert rows == [model(**row) for row in PLAIN]
            for model in (Owner, Guest):
                assert await db.fetch_all(sa.select(model)) == [model(**row) for row in OWNED]

    async def test_two_models_of_one_row(self, db):
        (row,) = await db.fetch_all(sa.select(A, B).where(A.id == 1))
        assert row == (A(**PLAIN[0]), B(**PLAIN[0]))

    async def test_a_plain_table_belongs_to_the_model_that_declared_it(self, db):
        """A model that only sits over a table does not claim statements on the table:
        declaring one elsewhere would change what they return."""
        assert await db.fetch_all(sa.select(plain).order_by(plain.c.id)) == [(1, "x"), (2, "y")]
        assert await db.fetch_all(sa.select(Owner.__table__)) == [Owner(**OWNED[0])]
        assert rf.model_for(plain) is None
        assert rf.model_for(Guest.__table__) is Owner

    async def test_sqlalchemys_own_connection_and_session_read_columns(self, db):
        async with AsyncSession(db.sa_engine) as session:
            conn = await session.connection()
            for run in (session.execute, conn.execute):
                for model in (A, B):
                    rows = (await run(sa.select(model).order_by(model.id))).all()
                    assert rows == [(1, "x"), (2, "y")]
                    assert rows[0]._mapping[model.name] == "x"

    async def test_one_lambda_statement_per_model(self, db):
        def read(model):
            return sa.lambda_stmt(lambda: sa.select(model).where(model.id == 1))

        for model in (A, B, A):
            assert await db.fetch_all(read(model)) == [model(**PLAIN[0])]


class TestAliases:
    async def test_two_models_over_one_subquery(self, db):
        """`alias(of=)` leaves the subquery itself alone."""
        sub = sa.select(plain).subquery()
        first, second = rf.alias(A, of=sub), rf.alias(Renamed, of=sub)
        assert type(await db.fetch_one(sa.select(first))) is A
        assert type(await db.fetch_one(sa.select(second))) is Renamed
        assert type(await db.fetch_one(sa.select(sub))) is tuple

    async def test_a_self_join_of_two_models(self, db):
        other = rf.alias(B, "other")
        rows = await db.fetch_all(
            sa.select(A, other).outerjoin(other, other.id > A.id).order_by(A.id)
        )
        assert rows == [(A(**PLAIN[0]), B(**PLAIN[1])), (A(**PLAIN[1]), None)]

    def test_a_model_over_a_cte_keeps_its_model_when_aliased(self):
        class Recent(SharedBase):
            __table__ = sa.select(plain).cte("recent")
            id: Mapped[int]
            name: Mapped[str]

        other = rf.alias(Recent, "other")
        statement = sa.select(Recent, other).join(other, other.id == Recent.id)
        assert entities(statement) == [("Recent", False), ("Recent", False)]
        assert str(statement).count("WITH recent AS") == 1

    async def test_a_declared_cte_mixes_with_its_undeclared_self(self, db):
        """Annotated and plain, it is one CTE to the compiler, and one FROM."""
        cte = sa.select(plain).where(plain.c.id == 1).cte("recent")
        first = rf.alias(A, of=cte)
        statement = sa.select(first, cte.c.name).where(
            first.id.in_(sa.select(cte.c.id))
        )
        assert await db.fetch_all(statement) == [(A(**PLAIN[0]), "x")]


class Renamed(SharedBase):
    """A third model, for the one check (`alias(of=)`) that wants columns in order."""

    __table__ = plain
    id: Mapped[int]
    name: Mapped[str]


class TestNullability:
    """A join holds the annotated table or the plain one, as the caller wrote it."""

    @pytest.mark.parametrize("target", [A, plain], ids=["model", "table"])
    @pytest.mark.parametrize("source", [Owner, Owner.__table__], ids=["model", "table"])
    def test_an_outer_join_is_seen_through_either(self, source, target):
        on = Owner.plain_id == plain.c.id
        for model in (A, B):
            statement = sa.select(Guest, model).select_from(sa.outerjoin(source, target, on))
            assert entities(statement) == [("Guest", False), (model.__name__, True)]

    def test_both_models_of_an_outer_joined_table_are_nullable(self):
        statement = sa.select(Owner, A, B).select_from(Owner).outerjoin(A)
        assert entities(statement) == [("Owner", False), ("A", True), ("B", True)]

    def test_only_the_outer_joined_alias_is_nullable(self):
        left, right = rf.alias(A, "left"), rf.alias(A, "right")
        statement = (
            sa.select(A, left, right, B)
            .join(left, left.id == A.id)
            .outerjoin(right, right.id == A.id)
        )
        assert entities(statement) == [("A", False), ("A", False), ("A", True), ("B", False)]

    async def test_it_hydrates_to_none(self, db):
        rows = await db.fetch_all(
            sa.select(B, Guest).outerjoin(Guest).order_by(B.id)
        )
        assert rows == [(B(**PLAIN[0]), Guest(**OWNED[0])), (B(**PLAIN[1]), None)]


class TestWrites:
    async def test_returning_each_model(self, db):
        for n, model in enumerate((A, B, A), start=3):
            row = {"id": n, "name": "new"}
            assert await db.fetch_all(sa.insert(model).values(row).returning(model)) == [
                model(**row)
            ]
            renamed = sa.update(model).where(model.id == n).values(name="z").returning(model)
            assert await db.fetch_all(renamed) == [model(id=n, name="z")]
            deleted = sa.delete(model).where(model.id == n).returning(model)
            assert await db.fetch_all(deleted) == [model(id=n, name="z")]

    async def test_an_executemany_with_returning(self, db):
        rows = [{"id": n, "name": "many"} for n in (3, 4)]
        async with db.begin() as conn:
            for model in (A, B):
                await conn.execute(sa.delete(model).where(model.id > 2))
                result = await conn.execute(
                    sa.insert(model).returning(model, sort_by_parameter_order=True), rows
                )
                assert result.scalars().all() == [model(**row) for row in rows]


class TestRendering:
    """Selecting the model renders what selecting its table does."""

    @pytest.mark.parametrize(
        "build",
        [
            lambda m: sa.select(m).where(plain.c.id == 1),
            lambda m: sa.select(m).with_for_update(of=m),
            lambda m: sa.select(Owner.id).join(m),
            lambda m: sa.select(Owner.id).where(
                sa.exists().where(Owner.plain_id == plain.c.id).select_from(m)
            ),
            lambda m: sa.select(m).where(sa.exists().where(Owner.plain_id == plain.c.id)),
            lambda m: sa.select(sa.func.count()).select_from(m).join(Owner),
            lambda m: sa.union_all(sa.select(m), sa.select(m)),
            lambda m: sa.select(sa.select(m).subquery("s")),
            lambda m: sa.select(sa.select(m).cte("c")),
            lambda m: sa.select(m).filter_by(name="x"),
            lambda m: sa.update(m).where(plain.c.id == Owner.plain_id).values(name="x"),
            lambda m: sa.delete(m).where(plain.c.id == Owner.plain_id),
        ],
    )
    def test_it_is_the_tables(self, build):
        def sql(target):
            return str(build(target).compile(dialect=postgresql.dialect()))

        assert sql(A) == sql(B) == sql(plain)


class TestIdentity:
    def test_the_table_and_its_columns_stay_plain(self):
        for model, table in ((A, plain), (B, plain), (Guest, Owner.__table__)):
            assert model.__table__ is table
            assert model.id is table.c.id
        assert metadata.tables["st_plain"] is plain
        assert not plain._annotations and not Owner.__table__._annotations

    def test_a_model_has_one_stable_cache_key_of_its_own(self):
        """Pins `_annotate`, and that `Table._gen_cache_key` holds the annotations."""
        keys = [sa.select(m)._generate_cache_key() for m in (A, A, B, plain)]
        assert None not in keys
        assert keys[0] == keys[1]
        assert keys[0] != keys[2] != keys[3] != keys[0]

    def test_a_table_altered_after_the_declaration_is_selected_as_altered(self):
        table = sa.Table("late", sa.MetaData(), sa.Column("id", sa.Integer, primary_key=True))

        class Late(SharedBase):
            __table__ = table
            id: Mapped[int]

        table.schema = "tenant"
        assert "FROM tenant.late" in str(sa.select(Late))

    def test_a_subclass_does_not_select_its_parents_rows(self):
        """`Named` inherits `__table__`; its `select()` used to return `A` objects."""

        class Named(A):
            pass

        with pytest.raises(rf.DeclarationError, match="Named is abstract"):
            sa.select(Named)
        with pytest.raises(rf.DeclarationError, match="Named is abstract"):
            rf.alias(Named)

    def test_a_pickled_statement_keeps_its_model(self):
        for model in (A, Guest):
            statement = pickle.loads(pickle.dumps(sa.select(model).where(model.id == 1)))  # noqa: S301
            (entity,) = rf.plan(statement).entities
            assert entity[1] is model
