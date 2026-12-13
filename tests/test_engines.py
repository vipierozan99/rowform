"""Engine behaviour, on both backends.

Every test here runs once per driver — aiosqlite, asyncpg, psycopg — because
they differ in exactly the place the design is most exposed: sqlite hands back
strings for temporal types and integers for booleans, postgres decodes natively.
"""

from __future__ import annotations

import warnings

import pytest
import sqlalchemy as sa
from conftest import Author, Base, Book, Tag, create_all, drop_all, engine_at, sqlite_url
from sqlalchemy import event
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Mapped

import rowform as rf


class TestLifecycle:
    """rowform has no lifecycle of its own any more — the `AsyncEngine` it wraps
    has one, and it stays the caller's. What is left to assert is that the
    wrapping is honest about what it accepts."""

    def test_it_exposes_the_engine_it_wraps(self, sqlite_path):
        sa_engine = create_async_engine(sqlite_url(sqlite_path))
        db = rf.Engine(sa_engine)
        assert db.sa_engine is sa_engine
        assert db.dialect is sa_engine.dialect

    def test_a_sync_engine_is_refused(self, sqlite_path):
        """`create_engine` gives an `Engine`, whose connections are not
        awaitable — rowform runs statements on the driver connection itself, so
        there would be nothing to await."""
        with pytest.raises(rf.ConfigurationError, match="AsyncEngine"):
            rf.Engine(sa.create_engine(f"sqlite:///{sqlite_path}"))  # pyright: ignore[reportArgumentType]

    def test_a_url_is_not_an_engine(self, sqlite_path):
        with pytest.raises(rf.ConfigurationError, match="create_async_engine"):
            rf.Engine(sqlite_url(sqlite_path))  # pyright: ignore[reportArgumentType]

    async def test_wrapping_an_engine_again_keeps_no_old_wrapper(self, engine):
        """The cursor listeners are the engine's for its lifetime, so they must not
        hold a wrapper: one per request would never be freed."""
        import gc
        import weakref

        before = len(engine.sa_engine.sync_engine.dispatch.before_cursor_execute)
        dropped = weakref.ref(rf.Engine(engine.sa_engine))
        gc.collect()
        assert dropped() is None
        assert len(engine.sa_engine.sync_engine.dispatch.before_cursor_execute) == before

    async def test_two_wrappers_each_report_their_own_statements(self, engine):
        other = rf.Engine(engine.sa_engine.execution_options(compiled_cache={}))
        mine: list[str] = []
        theirs: list[str] = []
        engine.observer = lambda sql, *_: mine.append(sql)
        other.observer = lambda sql, *_: theirs.append(sql)
        await engine.fetch_all(sa.select(Author.id))
        await other.fetch_all(sa.select(Author.name))
        engine.observer = None
        assert ["name" in sql for sql in mine + theirs] == [False, True]
        assert len(mine) == len(theirs) == 1

    async def test_disposing_the_engine_is_the_callers_business(self, tmp_path):
        """rowform never disposes what it did not open, so a disposed engine
        fails as SQLAlchemy's, not with an invented state error."""
        sa_engine = create_async_engine(sqlite_url(str(tmp_path / "dispose.sqlite3")))
        db = rf.Engine(sa_engine)
        await create_all(db, Base.metadata)
        await sa_engine.dispose()
        # A disposed engine opens a fresh pool rather than refusing, which is
        # SQLAlchemy's documented behaviour and now rowform's too.
        assert await db.fetch_all(sa.select(Author)) == []


class TestFetchAll:
    async def test_returns_hydrated_instances(self, engine):
        authors = await engine.fetch_all(sa.select(Author).order_by(Author.id))
        assert [a.name for a in authors] == ["ada", "brian", "carol", "dan"]
        assert all(isinstance(a, Author) for a in authors)

    async def test_booleans_are_real_bools_on_both_backends(self, engine):
        authors = await engine.fetch_all(sa.select(Author).order_by(Author.id))
        assert [a.active for a in authors] == [True, True, False, True]
        assert all(isinstance(a.active, bool) for a in authors)

    async def test_where_and_limit(self, engine):
        rows = await engine.fetch_all(
            sa.select(Author).where(Author.active.is_(True)).order_by(Author.id).limit(2)
        )
        assert [a.id for a in rows] == [1, 2]

    async def test_empty_result(self, engine):
        assert await engine.fetch_all(sa.select(Author).where(Author.id == 999)) == []

    async def test_in_expansion(self, engine):
        """`in_` compiles to one POSTCOMPILE placeholder and is only expanded at
        bind time, which rewrites the SQL string per call."""
        query = engine.prepare(sa.select(Author).where(Author.id.in_([1, 3])))
        rows = await engine.fetch_all(query)
        assert sorted(a.id for a in rows) == [1, 3]

    async def test_a_prepared_query_carries_its_compile(self, engine):
        read = engine.prepare(sa.select(Author.name).where(Author.id == 1))
        assert read.dialect is engine.dialect
        assert read.sql == str(read.statement.compile(dialect=engine.dialect))
        assert (read.is_select, read.returns_rows) == (True, True)
        returning = engine.prepare(sa.insert(Author.__table__).returning(Author.id))
        assert (returning.is_select, returning.returns_rows) == (False, True)

    async def test_bindparam_is_reusable_across_calls(self, engine):
        query = engine.prepare(
            sa.select(Author).where(Author.id > sa.bindparam("floor")).order_by(Author.id)
        )
        assert [a.id for a in await engine.fetch_all(query, floor=2)] == [3, 4]
        assert [a.id for a in await engine.fetch_all(query, floor=0)] == [1, 2, 3, 4]

    @pytest.mark.own_cache
    async def test_a_statement_is_planned_once_per_shape(self, engine):
        await engine.fetch_all(sa.select(Author).where(Author.id == 1))
        before = engine.cached_statements
        await engine.fetch_all(sa.select(Author).where(Author.id == 2))
        assert engine.cached_statements == before, "same shape, different literal"

        await engine.fetch_all(sa.select(Author.name))
        assert engine.cached_statements == before + 1

    async def test_a_cached_statement_uses_the_callers_literals(self, engine):
        """The structural cache key ignores literal values, so `where(id == 2)`
        reuses the query compiled from `where(id == 1)`. Without carrying the
        caller's own bind values along, it would silently answer the first
        query's question."""
        first = await engine.fetch_all(sa.select(Author).where(Author.id == 1))
        second = await engine.fetch_all(sa.select(Author).where(Author.id == 2))
        assert [a.id for a in first] == [1]
        assert [a.id for a in second] == [2]

    async def test_a_cached_insert_uses_the_callers_values(self, engine):
        await engine.execute(sa.insert(Author.__table__).values(id=60, name="p", active=True))
        await engine.execute(sa.insert(Author.__table__).values(id=61, name="q", active=True))
        rows = await engine.fetch_all(sa.select(Author).where(Author.id > 59).order_by(Author.id))
        assert [(a.id, a.name) for a in rows] == [(60, "p"), (61, "q")]

    async def test_the_hydrator_is_built_once_and_reused(self, engine, monkeypatch):
        import rowform.engine

        built: list[object] = []
        original = rowform.engine.compile_hydrator

        def record(*args):
            built.append(args)
            return original(*args)

        monkeypatch.setattr(rowform.engine, "compile_hydrator", record)
        query = engine.prepare(sa.select(Author).where(Author.name != "nobody"))
        await engine.fetch_all(query)
        await engine.fetch_all(query)
        assert len(built) == 1

    async def test_fetch_one(self, engine):
        author = await engine.fetch_one(sa.select(Author).order_by(Author.id))
        assert author.name == "ada"
        assert await engine.fetch_one(sa.select(Author).where(Author.id == 999)) is None

    async def test_fetch_one_unwraps_a_single_selected_column(self, engine):
        """No `.scalar()` step: one selected entity is that entity, so a count
        comes back as an int (`planner.Plan.wrap`)."""
        assert await engine.fetch_one(sa.select(sa.func.count()).select_from(Author)) == 4
        assert await engine.fetch_one(sa.select(Author.name).where(Author.id == 1)) == "ada"

    async def test_a_write_without_returning_returns_no_rows(self, engine):
        query = engine.prepare(sa.insert(Tag.__table__))
        assert query.returns_rows is False and query.entities is None

    async def test_a_write_without_returning_is_refused(self, engine):
        with pytest.raises(ValueError, match="produces no rows"):
            await engine.fetch_all(sa.delete(Tag.__table__))


class TestStatementMatrix:
    """The planner matrix, end to end against real rows."""

    async def test_select_model(self, engine):
        rows = await engine.fetch_all(sa.select(Author).order_by(Author.id))
        assert isinstance(rows[0], Author)

    async def test_select_two_columns_is_a_tuple(self, engine):
        rows = await engine.fetch_all(sa.select(Author.id, Author.name).order_by(Author.id))
        assert rows[0] == (1, "ada")

    async def test_select_columns_reversed(self, engine):
        rows = await engine.fetch_all(sa.select(Author.name, Author.id).order_by(Author.id))
        assert rows[0] == ("ada", 1)
        assert isinstance(rows[0][0], str) and isinstance(rows[0][1], int)

    async def test_inner_join_two_models(self, engine):
        rows = await engine.fetch_all(sa.select(Author, Book).join(Book).order_by(Book.id))
        assert len(rows) == 4
        author, book = rows[0]
        assert (author.name, book.title) == ("ada", "structures")

    async def test_model_plus_column(self, engine):
        rows = await engine.fetch_all(
            sa.select(Author, Book.title).join(Book).order_by(Book.id)
        )
        assert isinstance(rows[0][0], Author)
        assert rows[0][1] == "structures"

    async def test_outer_join_yields_none_for_no_match(self, engine):
        rows = await engine.fetch_all(
            sa.select(Author, Book).outerjoin(Book).order_by(Author.id, Book.id)
        )
        by_author = {a.name: b for a, b in rows}
        assert by_author["dan"] is None
        assert by_author["carol"].title == "typography"

    async def test_an_outer_join_nested_on_the_right_yields_none(self, engine):
        """`a JOIN (b LEFT JOIN c)` keeps its parentheses as a grouping around the
        inner join, which the planner has to look inside."""
        tagged = Book.__table__.outerjoin(Tag.__table__)
        rows = await engine.fetch_all(
            sa.select(Author, Book, Tag)
            .select_from(Author.__table__.join(tagged))
            .order_by(Book.id)
        )
        assert [(b.title, t if t is None else t.label) for _a, b, t in rows] == [
            ("structures", "classic"),
            ("algorithms", None),
            ("compilers", "classic"),
            ("typography", None),
        ]
        assert [t is None for _a, _b, t in rows] == [False, True, False, True]
        rows = await engine.fetch_all(
            sa.select(Author, Book, Tag)
            .select_from(Author.__table__.outerjoin(Book.__table__.join(Tag.__table__)))
            .order_by(Author.id, Book.id)
        )
        assert [(a.name, b is None, t is None) for a, b, t in rows] == [
            ("ada", False, False),
            ("brian", False, False),
            ("carol", True, True),
            ("dan", True, True),
        ]

    async def test_three_way_join(self, engine):
        rows = await engine.fetch_all(
            sa.select(Author, Book, Tag).select_from(Author).join(Book).join(Tag)
            .order_by(Tag.id)
        )
        assert [(a.name, b.title, t.label) for a, b, t in rows] == [
            ("ada", "structures", "classic"),
            ("brian", "compilers", "classic"),
        ]

    async def test_aggregate(self, engine):
        assert await engine.fetch_all(sa.select(sa.func.count()).select_from(Author)) == [4]

    async def test_one_selected_column_is_unwrapped(self, engine):
        """One entity is one entity, model or scalar — the rule `fetch_all`'s
        overloads are written against."""
        names = await engine.fetch_all(sa.select(Author.name).order_by(Author.id))
        assert names == ["ada", "brian", "carol", "dan"]

    async def test_self_join_through_an_alias(self, engine):
        other = sa.alias(Author.__table__, "a2")
        rows = await engine.fetch_all(
            sa.select(Author, other)
            .join(other, Author.id < other.c.id)
            .order_by(Author.id, other.c.id)
        )
        first, second = rows[0]
        assert isinstance(first, Author) and isinstance(second, Author)
        assert first.id < second.id

    async def test_self_join_through_rowform_alias(self, engine):
        other = rf.alias(Author, "a2")
        rows = await engine.fetch_all(
            sa.select(Author, other)
            .join(other, Author.id < other.id)
            .where(other.active)
            .order_by(Author.id, other.id)
        )
        first, second = rows[0]
        assert isinstance(first, Author) and isinstance(second, Author)
        assert first.id < second.id and second.active is True

    async def test_a_cte_hydrates_as_a_model(self, engine):
        active = rf.alias(Author, of=sa.select(Author).where(Author.active).cte("active"))
        rows = await engine.fetch_all(sa.select(active).order_by(active.id))
        assert [a.name for a in rows] == ["ada", "brian", "dan"]
        assert all(isinstance(a, Author) for a in rows)

    async def test_a_model_over_a_selectable_hydrates(self, engine):
        """Declared in its own order; the rows come back in the selectable's."""

        class AdaBook(Base):
            __table__ = (
                sa.select(Book.title, Book.id).where(Book.author_id == 1).subquery("ada_books")
            )
            id: Mapped[int]
            title: Mapped[str]

        rows = await engine.fetch_all(sa.select(AdaBook).order_by(AdaBook.id))
        assert rows == [AdaBook(id=10, title="structures"), AdaBook(id=11, title="algorithms")]

    async def test_a_text_column_keeps_its_slot(self, engine):
        """`selected_columns` leaves a bare `text()` out; the driver does not. A
        compound's columns are its first select's, whatever the others hold."""
        first = sa.select(sa.text("'a'"), Author.id).where(Author.id == 1)
        second = sa.select(sa.literal_column("'b'"), Author.id).where(Author.id == 2)
        assert await engine.fetch_all(first) == [("a", 1)]
        assert await engine.fetch_all(first.union_all(second).order_by(sa.text("2"))) == [
            ("a", 1),
            ("b", 2),
        ]

    async def test_a_cartesian_product_warns_as_core_does(self, engine):
        """The engine's `enable_from_linting` (on by default) reaches the compile."""
        unjoined = sa.select(Author.id, Book.id).where(Author.id == 1, Book.id == 10)
        with pytest.warns(sa.exc.SAWarning, match="cartesian product"):
            await engine.fetch_all(unjoined)

    async def test_from_linting_off_is_honoured(self, tmp_path):
        url = sqlite_url(str(tmp_path / "lint.sqlite3"))
        async with engine_at(url, enable_from_linting=False) as db:
            await create_all(db, Base.metadata)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                await db.fetch_all(sa.select(Author.id, Book.id))

    async def test_a_subquery_joins_back_against_its_table(self, engine):
        newest = rf.alias(
            Author, of=sa.select(Author).order_by(Author.id.desc()).limit(2).subquery()
        )
        rows = await engine.fetch_all(
            sa.select(Book, newest).join(newest, Book.author_id == newest.id).order_by(Book.id)
        )
        assert [(b.title, a.name) for b, a in rows] == [("typography", "carol")]

    @pytest.mark.parametrize("first", ["core", "another rf.Engine"])
    async def test_an_outer_join_compiled_first_for_another_statement(self, engine, first):
        """Core's cache hands back the compile of whichever equal statement ran first.
        The unmatched side is still `None`, though the FROM objects that compile saw
        are not this statement's."""

        def statement():
            books = rf.alias(Book, of=sa.select(Book).subquery("other"))
            return (
                sa.select(Author, books)
                .outerjoin(books, books.author_id == Author.id)
                .order_by(Author.id, books.id)
            )

        if first == "core":
            async with engine.sa_engine.connect() as conn:
                await conn.execute(statement())
        else:
            await rf.Engine(engine.sa_engine).fetch_all(statement())
        rows = await engine.fetch_all(statement())
        assert [(a.name, b is None) for a, b in rows][-1] == ("dan", True)

    async def test_an_outer_match_is_decided_by_the_key_not_by_decoded_nulls(self):
        """Core decodes the row before rowform sees it, and a type may decode NULL to
        a value; the key of a missing match is NULL whatever its other columns say."""

        class Defaulted(sa.types.TypeDecorator[str]):
            impl = sa.String
            cache_ok = True

            def process_result_value(self, value, dialect):
                return "<missing>" if value is None else value

        class Local(rf.Base):
            metadata = sa.MetaData()

        class Parent(Local):
            __tablename__ = "parent"
            id: Mapped[int] = rf.mapped_column(primary_key=True)

        class Child(Local):
            __tablename__ = "child"
            id: Mapped[int] = rf.mapped_column(primary_key=True)
            parent_id: Mapped[int] = rf.mapped_column(sa.ForeignKey("parent.id"))
            note: Mapped[str] = rf.mapped_column(Defaulted(), nullable=True)

        db = rf.Engine(create_async_engine("sqlite+aiosqlite://"))
        try:
            async with db.begin() as conn:
                await conn.sa_connection.run_sync(Local.metadata.create_all)
                await conn.execute(sa.insert(Parent.__table__), [{"id": 1}, {"id": 2}])
                await conn.execute(
                    sa.insert(Child.__table__), [{"id": 10, "parent_id": 1, "note": None}]
                )
            statement = sa.select(Parent, Child).outerjoin(Child).order_by(Parent.id)
            [(_, child), (_, missing)] = await db.fetch_all(statement)
        finally:
            await db.sa_engine.dispose()
        assert (child.id, child.note) == (10, "<missing>")
        assert missing is None

    async def test_group_by_and_having(self, engine):
        rows = await engine.fetch_all(
            sa.select(Author.name, sa.func.count(Book.id))
            .join(Book)
            .group_by(Author.name)
            .having(sa.func.count(Book.id) > 1)
        )
        assert rows == [("ada", 2)]

    async def test_a_subquery_of_scalars(self, engine):
        prolific = (
            sa.select(Book.author_id)
            .group_by(Book.author_id)
            .having(sa.func.count(Book.id) > 1)
            .scalar_subquery()
        )
        rows = await engine.fetch_all(sa.select(Author).where(Author.id.in_(prolific)))
        assert [a.name for a in rows] == ["ada"]


class _ShoutedName(sa.sql.expression.ColumnElement[str]):
    """An element with no generic compilation: only the dialects below render it."""

    type = sa.String()
    inherit_cache = True


@compiles(_ShoutedName, "sqlite")
@compiles(_ShoutedName, "postgresql")
def _render_shouted_name(element, compiler, **kw):
    return "upper(t_authors.name)"


class TestDialectOnlyConstructs:
    """What only the engine's dialect can render. Core runs these; planning one
    must not need any other compiler."""

    async def test_an_element_compiled_for_this_dialect_only(self, engine):
        statement = sa.select(Author.id, _ShoutedName()).select_from(Author).where(Author.id == 1)
        for _ in range(2):  # a miss, then a hit
            assert await engine.fetch_all(statement) == [(1, "ADA")]
            assert (await engine.execute(statement)).all() == [(1, "ADA")]
        assert "String" in repr(engine.prepare(statement))

    async def test_a_postgres_array_slice(self, engine):
        if engine.dialect.name == "sqlite":
            pytest.skip("sqlite has no ARRAY")
        statement = sa.select(postgresql.array([1, 2, 3])[1:2], Author.id).where(Author.id == 1)
        for _ in range(2):
            assert await engine.fetch_all(statement) == [([1, 2], 1)]
        assert "ARRAY" in repr(engine.prepare(statement))


class TestWrites:
    async def test_insert_and_read_back(self, engine):
        await engine.execute(
            sa.insert(Author.__table__).values(id=90, name="eve", active=True)
        )
        assert (await engine.fetch_one(sa.select(Author).where(Author.id == 90))).name == "eve"

    async def test_insert_many(self, engine):
        await engine.execute(
            sa.insert(Tag.__table__),
            [{"id": 200 + i, "book_id": 10, "label": f"l{i}"} for i in range(3)],
        )
        assert await engine.fetch_one(sa.select(sa.func.count()).select_from(Tag)) == 5

    async def test_update(self, engine):
        await engine.execute(
            sa.update(Author.__table__).where(Author.id == 1).values(name="ada l.")
        )
        assert await engine.fetch_one(sa.select(Author.name).where(Author.id == 1)) == "ada l."

    async def test_delete(self, engine):
        await engine.execute(sa.delete(Tag.__table__).where(Tag.id == 100))
        assert await engine.fetch_one(sa.select(sa.func.count()).select_from(Tag)) == 1

    async def test_returning_hydrates(self, engine):
        rows = await engine.fetch_all(
            sa.insert(Author.__table__)
            .values(id=91, name="frank", active=False)
            .returning(Author.__table__)
        )
        assert isinstance(rows[0], Author)
        assert (rows[0].name, rows[0].active) == ("frank", False)

    async def test_a_text_column_keeps_its_slot_in_returning(self, engine):
        rows = await engine.fetch_all(
            sa.insert(Author.__table__)
            .values(id=91, name="frank", active=False)
            .returning(Author.id, sa.text("'x'"))
        )
        assert rows == [(91, "x")]

    async def test_an_unscoped_write_is_committed_not_merely_visible(self, engine):
        """Read back through a second engine: the pool that wrote would still see a
        write psycopg's release-time rollback discards."""
        await engine.execute(
            sa.insert(Author.__table__).values(id=95, name="unscoped", active=True)
        )
        url = engine.sa_engine.url.render_as_string(hide_password=False)
        async with engine_at(url) as elsewhere:
            name = await elsewhere.fetch_one(sa.select(Author.name).where(Author.id == 95))
        assert name == "unscoped"

    async def test_a_one_shot_read_is_never_committed(self, engine):
        """Whichever one-shot runs it, a SELECT's scope ends without a COMMIT: one
        would be a round trip the read did not need."""
        commits: list[object] = []
        event.listen(engine.sa_engine.sync_engine, "commit", commits.append)
        statement = sa.select(Author).where(Author.id > sa.bindparam("floor"))
        await engine.fetch_all(statement, floor=0)
        await engine.fetch_all(engine.prepare(statement), floor=0)
        await engine.fetch_one(statement, floor=0)
        _ = [a async for a in engine.fetch_iter(statement, floor=0)]
        await engine.execute(statement, {"floor": 0})
        assert await engine.scalar(statement, {"floor": 3}) is not None
        assert len((await engine.scalars(statement, {"floor": 3})).all()) == 1
        assert commits == []

        await engine.execute(sa.update(Author.__table__).values(active=True))
        assert len(commits) == 1

    async def test_execute_returns_a_sqlalchemy_result(self, engine):
        result = await engine.execute(sa.select(Author).order_by(Author.id))
        assert [a.name for a in result.scalars().all()] == ["ada", "brian", "carol", "dan"]

    async def test_execute_reports_cores_rowcount_for_a_write(self, engine):
        """Core's own: psycopg reports -1 for an INSERT whose key came back by
        implicit RETURNING."""
        result = await engine.execute(
            sa.insert(Author.__table__).values(id=70, name="p", active=True)
        )
        async with engine.sa_engine.begin() as conn:
            core = await conn.execute(
                sa.insert(Author.__table__).values(id=71, name="q", active=True)
            )
        assert result.rowcount == core.rowcount
        assert result.returns_rows is False

    async def test_an_executemany_refuses_an_expanding_bind(self, engine):
        """An expanding IN rewrites the SQL per parameter set; executemany sends
        one string for all of them, so Core refuses it. With the widest set last a
        psycopg executemany would otherwise update the first set's rows.
        """
        statement = (
            sa.update(Tag.__table__)
            .where(Tag.id.in_(sa.bindparam("ids", expanding=True)))
            .values(label=sa.bindparam("new_label"))
        )
        sets = [
            {"ids": [100], "new_label": "a"},
            {"ids": [100, 101], "new_label": "b"},
        ]
        refused = "'expanding' parameters can't be used with executemany"
        with pytest.raises(sa.exc.StatementError, match=refused):
            await engine.execute(statement, sets)
        labels = await engine.fetch_all(sa.select(Tag.label).order_by(Tag.id))
        assert labels == ["classic", "classic"]

    async def test_an_empty_batch_fails_as_in_core(self, engine):
        """No parameter sets is one execution with none, as in Core, so a statement
        whose binds have no default is refused rather than skipped.
        """
        statement = sa.update(Tag.__table__).values(label=sa.bindparam("new_label"))
        missing = "A value is required for bind parameter 'new_label'"
        async with engine.sa_engine.connect() as conn:
            with pytest.raises(sa.exc.StatementError, match=missing):
                await conn.execute(statement, [])
        with pytest.raises(sa.exc.StatementError, match=missing):
            await engine.execute(statement, [])


_STAMPED_METADATA = sa.MetaData()
STAMPED = sa.Table(
    "t_stamped",
    _STAMPED_METADATA,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String),
    sa.Column("version", sa.Integer, default=1, onupdate=lambda: 2),
    sa.Column("doubled", sa.Integer, default=lambda ctx: ctx.get_current_parameters()["id"] * 2),
    sa.Column("note", sa.String, server_default="none"),
)


@pytest.fixture
async def stamped(engine):
    await drop_all(engine, _STAMPED_METADATA)
    await create_all(engine, _STAMPED_METADATA)
    yield engine
    await drop_all(engine, _STAMPED_METADATA)


#: A key whose SQL default Core runs ahead of the INSERT, since without RETURNING
#: there is no other way to learn it.
PRE_EXECUTED = sa.Table(
    "t_pre_executed",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True, default=sa.text("7")),
    sa.Column("name", sa.String),
    implicit_returning=False,
)


class TestColumnDefaults:
    """Python-side `default=`/`onupdate=` are filled at execute time by Core's
    execution context; rowform binds the compiled parameters itself, so it has to
    fill them the same way or the column goes out as NULL.
    """

    async def test_an_omitted_column_gets_its_default(self, stamped):
        await stamped.execute(sa.insert(STAMPED).values(id=3, name="a"))
        row = (await stamped.execute(sa.select(STAMPED))).one()
        assert (row.version, row.doubled) == (1, 6)

    async def test_a_supplied_value_wins_over_the_default(self, stamped):
        """In `values()` or as an execute-time parameter, as with Core."""
        await stamped.execute(sa.insert(STAMPED).values(id=1, name="a", version=5))
        await stamped.execute(sa.insert(STAMPED).values(id=2, name="b"), {"doubled": 0})
        rows = (await stamped.execute(sa.select(STAMPED).order_by(STAMPED.c.id))).all()
        assert [(r.version, r.doubled) for r in rows] == [(5, 2), (1, 0)]

    async def test_a_supplied_value_leaves_the_later_defaults_to_run(self, stamped):
        await stamped.execute(sa.insert(STAMPED).values(id=2, name="b"), {"version": 5})
        row = (await stamped.execute(sa.select(STAMPED))).one()
        assert (row.version, row.doubled) == (5, 4)

    async def test_parameters_that_omit_a_column_get_its_default(self, stamped):
        """Core compiles `insert(table)` with the caller's keys; so does rowform, once
        per key set, so an omitted column is defaulted, or left to the server."""
        await stamped.execute(sa.insert(STAMPED), {"id": 1, "name": "a"})
        await stamped.execute(
            sa.insert(STAMPED), [{"id": 2, "name": "b"}, {"id": 3, "name": "c"}]
        )
        await stamped.execute(sa.insert(STAMPED), [{"id": 4, "name": "d", "version": 9}])
        rows = (await stamped.execute(sa.select(STAMPED).order_by(STAMPED.c.id))).all()
        assert [(r.version, r.doubled, r.note) for r in rows] == [
            (1, 2, "none"),
            (1, 4, "none"),
            (1, 6, "none"),
            (9, 8, "none"),
        ]

    async def test_a_multi_row_values_defaults_each_row_from_its_own(self, stamped):
        """A default that reads its row's parameters gets that row's, as in Core."""
        await stamped.execute(sa.insert(STAMPED).values([{"id": 1, "name": "a"}, {"id": 5, "name": "b"}]))
        rows = (await stamped.execute(sa.select(STAMPED.c.doubled).order_by(STAMPED.c.id))).all()
        assert [r.doubled for r in rows] == [2, 10]

    async def test_an_update_by_parameters_gets_its_onupdate(self, stamped):
        await stamped.execute(sa.insert(STAMPED).values(id=1, name="a"))
        stmt = sa.update(STAMPED).where(STAMPED.c.id == sa.bindparam("key")).returning(STAMPED)
        async with stamped.begin() as conn:
            (row,) = (await conn.execute(stmt, {"key": 1, "name": "b"})).all()
        assert (row.name, row.version) == ("b", 2)

    async def test_a_default_only_the_database_can_run_is_a_statement_of_its_own(
        self, engine
    ):
        """Core runs `SELECT 7` first and binds the answer. The caller wrote it as a
        default, not as a statement, so the observer reports it as one."""
        await drop_all(engine, PRE_EXECUTED.metadata)
        await create_all(engine, PRE_EXECUTED.metadata)
        sent: list[str] = []
        try:
            engine.observer = lambda sql, *_: sent.append(sql)
            await engine.execute(sa.insert(PRE_EXECUTED).values(name="a"))
            engine.observer = None
            assert len(sent) == 2 and sent[0].startswith("SELECT 7"), sent
            assert await engine.fetch_all(sa.select(PRE_EXECUTED.c.id)) == [7]
        finally:
            await drop_all(engine, PRE_EXECUTED.metadata)

    async def test_an_update_gets_its_onupdate(self, stamped):
        await stamped.execute(sa.insert(STAMPED).values(id=1, name="a"))
        changed = await stamped.fetch_all(
            sa.update(STAMPED).where(STAMPED.c.id == 1).values(name="b").returning(STAMPED.c.version)
        )
        assert changed == [2]
        pinned = await stamped.fetch_all(
            sa.update(STAMPED).where(STAMPED.c.id == 1).values(version=7).returning(STAMPED.c.version)
        )
        assert pinned == [7]


class TestSchema:
    async def test_drop_all_then_create_all_round_trips(self, engine):
        await drop_all(engine, Base.metadata)
        await create_all(engine, Base.metadata)
        assert await engine.fetch_all(sa.select(Author)) == []

    async def test_drop_all_tolerates_a_missing_schema(self, engine):
        await drop_all(engine, Base.metadata)
        await drop_all(engine, Base.metadata)

    async def test_the_ddl_creates_enum_types_before_their_tables(self, engine):
        """A hand-rolled loop over `sorted_tables` omits `CREATE TYPE`, and the
        table then fails to create on postgres. The DDL comes from SQLAlchemy's
        own SchemaGenerator so it cannot."""
        statements = []
        mock = sa.create_mock_engine(
            f"{engine.dialect.name}://",
            lambda element, *a, **kw: statements.append(
                str(element.compile(dialect=engine.dialect)).strip()
            ),
        )
        Base.metadata.create_all(mock, checkfirst=False)
        if engine.dialect.supports_native_enum:
            assert any(s.startswith("CREATE TYPE") for s in statements)
            types = next(i for i, s in enumerate(statements) if s.startswith("CREATE TYPE"))
            wide = next(i for i, s in enumerate(statements) if "CREATE TABLE t_wide" in s)
            assert types < wide

