"""The compatibility track: `conn.execute()` returns a real SQLAlchemy `Result`.

The claim is not "close enough" but "the same object". rowform hydrates the rows
and hands the list to `IteratorResult` — which builds a `Row` only if one is
asked for — so what is asserted below is that every accessor behaves as it does
upstream, including the ones nothing in rowform implements.

The matrix is deliberate: one entity, one scalar column, two entities, two scalar
columns, an entity beside a scalar, and a statement with no result set. Those are
the shapes where `.all()`, `.scalars()` and `.mappings()` disagree with each
other, and the single-entity case is the one where rowform's own `fetch_all()`
differs — `[User]` there against `[Row(User,)]` here.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import Author, Book

import rowform as rf


class TestOneEntity:
    """`select(Author)` — the shape where the two tracks differ."""

    async def test_all_gives_rows_not_entities(self, engine):
        async with engine.connect() as conn:
            rows = (await conn.execute(sa.select(Author).order_by(Author.id))).all()
        assert isinstance(rows[0], sa.Row)
        assert rows[0][0].name == "ada"
        assert len(rows[0]) == 1

    async def test_the_hot_track_gives_the_entity(self, engine):
        """Same statement, other track, no Row."""
        async with engine.connect() as conn:
            rows = await conn.fetch_all(sa.select(Author).order_by(Author.id))
        assert isinstance(rows[0], Author)

    async def test_scalars_unwraps(self, engine):
        async with engine.connect() as conn:
            authors = (await conn.execute(sa.select(Author).order_by(Author.id))).scalars().all()
        assert [a.name for a in authors] == ["ada", "brian", "carol", "dan"]

    async def test_a_row_is_a_tuple(self, engine):
        async with engine.connect() as conn:
            rows = (await conn.execute(sa.select(Author).order_by(Author.id))).all()
        assert rows[0][0].name == "ada"

    async def test_attribute_access_by_entity_name(self, engine):
        async with engine.connect() as conn:
            row = (await conn.execute(sa.select(Author).order_by(Author.id))).first()
        assert row.Author.name == "ada"

    async def test_scalar_one_and_friends(self, engine):
        async with engine.connect() as conn:
            one = sa.select(Author).where(Author.id == 1)
            assert (await conn.execute(one)).scalar_one().name == "ada"
            assert (await conn.execute(one)).scalar_one_or_none().name == "ada"
            assert (await conn.execute(one)).scalar().name == "ada"
            none = sa.select(Author).where(Author.id == 999)
            assert (await conn.execute(none)).scalar_one_or_none() is None
            assert (await conn.execute(none)).scalar() is None

    async def test_iteration_yields_rows(self, engine):
        async with engine.connect() as conn:
            names = [row[0].name for row in await conn.execute(sa.select(Author).order_by(Author.id))]
        assert names == ["ada", "brian", "carol", "dan"]


class TestOneScalarColumn:
    async def test_all_and_scalars(self, engine):
        async with engine.connect() as conn:
            statement = sa.select(Author.name).order_by(Author.id)
            rows = (await conn.execute(statement)).all()
            assert rows[0][0] == "ada", "a 1-tuple, as SQLAlchemy gives"
            assert (await conn.execute(statement)).scalars().all()[0] == "ada"

    async def test_mappings_keys_off_the_column(self, engine):
        async with engine.connect() as conn:
            rows = (await conn.execute(sa.select(Author.name).order_by(Author.id))).mappings().all()
        assert rows[0] == {"name": "ada"}

    async def test_keys(self, engine):
        async with engine.connect() as conn:
            result = await conn.execute(sa.select(Author.name, Author.id))
        assert list(result.keys()) == ["name", "id"]

    async def test_a_null_value_is_still_a_row(self, engine):
        """A NULL must not read as "no row": `IteratorResult` takes a bare `None`
        from a scalar source as the end of the rows.
        """
        null = sa.select(sa.cast(sa.null(), sa.String))
        async with engine.connect() as conn:
            assert (await conn.execute(null)).one() == (None,)
            assert (await conn.execute(null)).first() == (None,)
            assert (await conn.execute(null)).one_or_none() == (None,)
            assert (await conn.execute(null)).scalar_one() is None
            assert (await conn.scalars(null)).one() is None
            assert await (await conn.stream(null)).one() == (None,)

    async def test_a_null_among_values_is_still_a_row(self, engine):
        """Values with no NULL keep the scalar fast path; a batch with one does not."""
        mixed = sa.select(
            sa.case((Author.id == 2, sa.null()), else_=Author.name).label("maybe")
        ).order_by(Author.id)
        async with engine.connect() as conn:
            assert (await conn.execute(mixed)).scalars().all() == ["ada", None, "carol", "dan"]
            assert (await conn.execute(mixed.where(Author.id >= 2))).first() == (None,)
            assert (await conn.execute(mixed.where(Author.id == 1))).scalar_one() == "ada"


class TestOneOuterJoinedEntity:
    async def test_no_match_is_a_row_holding_none(self, engine):
        """An outer-joined entity with no match hydrates to `None`, which is a row."""
        statement = sa.select(Book).select_from(Author).outerjoin(Book).where(Author.id == 4)
        async with engine.connect() as conn:
            assert (await conn.execute(statement)).one() == (None,)
            assert (await conn.execute(statement)).scalar_one() is None


class TestTwoEntities:
    async def test_all_is_already_a_tuple(self, engine):
        async with engine.connect() as conn:
            rows = (
                await conn.execute(
                    sa.select(Author, Book).outerjoin(Book).order_by(Author.id, Book.id)
                )
            ).all()
        assert len(rows[0]) == 2
        assert rows[0][0].name == "ada"

    async def test_scalars_takes_the_first(self, engine):
        async with engine.connect() as conn:
            firsts = (
                await conn.execute(
                    sa.select(Author, Book).outerjoin(Book).order_by(Author.id, Book.id)
                )
            ).scalars().all()
        assert all(isinstance(a, Author) for a in firsts)


class TestTwoScalarColumns:
    async def test_row_attribute_and_index_agree(self, engine):
        async with engine.connect() as conn:
            row = (await conn.execute(sa.select(Author.name, Author.id).order_by(Author.id))).first()
        assert row.name == "ada"
        assert row[1] == 1
        assert tuple(row) == ("ada", 1)

    async def test_mappings(self, engine):
        async with engine.connect() as conn:
            rows = (
                await conn.execute(sa.select(Author.name, Author.id).order_by(Author.id))
            ).mappings().all()
        assert rows[0] == {"name": "ada", "id": 1}

    async def test_scalars_index(self, engine):
        async with engine.connect() as conn:
            ids = (
                await conn.execute(sa.select(Author.name, Author.id).order_by(Author.id))
            ).scalars(1).all()
        assert ids == [1, 2, 3, 4]


class TestEntityBesideScalar:
    async def test_it_is_a_two_slot_row(self, engine):
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    sa.select(Author, Book.title).join(Book).order_by(Author.id).limit(1)
                )
            ).first()
        assert isinstance(row[0], Author)
        assert isinstance(row[1], str)


class TestTheExceptionsAreSQLAlchemysOwn:
    async def test_one_with_no_rows(self, engine):
        async with engine.connect() as conn:
            with pytest.raises(sa.exc.NoResultFound):
                (await conn.execute(sa.select(Author).where(Author.id == 999))).one()

    async def test_one_with_many_rows(self, engine):
        async with engine.connect() as conn:
            with pytest.raises(sa.exc.MultipleResultsFound):
                (await conn.execute(sa.select(Author))).one()

    async def test_one_or_none_with_many_rows(self, engine):
        async with engine.connect() as conn:
            with pytest.raises(sa.exc.MultipleResultsFound):
                (await conn.execute(sa.select(Author))).one_or_none()

    async def test_one_returns_the_row(self, engine):
        async with engine.connect() as conn:
            row = (await conn.execute(sa.select(Author).where(Author.id == 1))).one()
        assert row[0].name == "ada"


class TestNoResultSet:
    async def test_rowcount_and_returns_rows(self, engine):
        async with engine.begin() as conn:
            result = await conn.execute(
                sa.insert(Author.__table__).values(id=80, name="p", active=True)
            )
            core = await conn.sa_connection.execute(
                sa.insert(Author.__table__).values(id=82, name="r", active=True)
            )
        assert result.rowcount == core.rowcount  # psycopg: -1, as Core
        assert result.returns_rows is False

    async def test_a_result_set_reports_cores_rowcount_not_its_length(self, engine):
        """The driver's figure: -1 for a sqlite SELECT, and for psycopg's SELECT
        and INSERT ... RETURNING."""
        insert = sa.insert(Author.__table__).returning(Author.id)
        async with engine.begin() as conn:
            for ours, core in [
                (sa.select(Author), sa.select(Author)),
                (
                    insert.values(id=83, name="s", active=True),
                    insert.values(id=84, name="t", active=True),
                ),
            ]:
                result = await conn.execute(ours)
                expected = await conn.sa_connection.execute(core)
                assert len(result.all()) == len(expected.all())
                assert result.rowcount == expected.rowcount

    async def test_reading_it_raises_rather_than_returning_empty(self, engine):
        async with engine.begin() as conn:
            result = await conn.execute(
                sa.insert(Author.__table__).values(id=81, name="q", active=True)
            )
            for accessor in (result.all, result.first, result.scalar):
                with pytest.raises(sa.exc.ResourceClosedError):
                    accessor()

    async def test_a_write_with_returning_does_return(self, engine):
        """RETURNING is a result set, so it takes the normal path — no closed
        result, no ResourceClosedError."""
        async with engine.begin() as conn:
            result = await conn.execute(
                sa.insert(Author.__table__)
                .values(id=82, name="r", active=True)
                .returning(Author.__table__.c.name)
            )
            assert result.scalars().all() == ["r"]


class TestPartitionsAndUnique:
    async def test_partitions(self, engine):
        async with engine.connect() as conn:
            result = await conn.execute(sa.select(Author).order_by(Author.id))
            sizes = [len(p) for p in result.partitions(3)]
        assert sizes == [3, 1]

    async def test_unique_on_scalars(self, engine):
        async with engine.connect() as conn:
            result = await conn.execute(sa.select(Author.active))
            assert sorted(result.scalars().unique().all()) == [False, True]

    async def test_unique_on_entities_is_refused_by_the_dataclass(self, engine):
        """A rowform model is an `eq=True` dataclass, so Python sets `__hash__` to
        None and SQLAlchemy's identity-based dedupe cannot hash it. Recorded
        rather than worked around: the fix is `frozen=True` on the model."""
        async with engine.connect() as conn:
            result = await conn.execute(sa.select(Author))
            with pytest.raises(TypeError, match="unhashable"):
                result.unique().all()


class TestStreaming:
    async def test_stream_scalars(self, engine):
        async with engine.connect() as conn:
            result = await conn.stream(sa.select(Author).order_by(Author.id), chunk=2)
            names = [a.name async for a in result.scalars()]
        assert names == ["ada", "brian", "carol", "dan"]

    async def test_stream_partitions_honour_the_requested_size(self, engine):
        async with engine.connect() as conn:
            result = await conn.stream(sa.select(Author).order_by(Author.id))
            sizes = [len(p) async for p in result.partitions(3)]
        assert sizes == [3, 1]

    async def test_chunk_is_the_yield_per_that_core_sizes_by(self, engine):
        """`partitions()` and `fetchmany()` with no size take the stream's
        `yield_per`, so `chunk=3` must size them as Core's `yield_per=3` does."""
        statement = sa.select(Author).order_by(Author.id)
        async with engine.connect() as conn:
            ours = [len(p) async for p in (await conn.stream(statement, chunk=3)).partitions()]
            core = await conn.sa_connection.stream(statement.execution_options(yield_per=3))
            assert ours == [len(p) async for p in core.partitions()] == [3, 1]
            fetched = await (await conn.stream(statement, chunk=3)).fetchmany()
            core = await conn.sa_connection.stream(statement.execution_options(yield_per=3))
            assert len(fetched) == len(await core.fetchmany()) == 3

    async def test_a_yield_per_after_the_fact_is_the_fetch_size(self, engine, monkeypatch):
        """What the driver is asked for at a time, which bounds memory: the
        partitions out of Core's result, before rowform hydrates them."""
        fetched: list[int] = []
        partitions = rf.connection._partitions

        async def recording(run, result, size):
            async for part in partitions(run, result, size):
                fetched.append(len(part))
                yield part

        monkeypatch.setattr(rf.connection, "_partitions", recording)
        async with engine.connect() as conn:
            result = (await conn.stream(sa.select(Author))).yield_per(3)
            assert len([row async for row in result]) == 4
            scalars = await conn.stream_scalars(sa.select(Author), chunk=3)
            assert [len(p) async for p in scalars.partitions()] == [3, 1]
        assert fetched == [3, 1, 3, 1]

    @pytest.mark.parametrize("chunk", [0, -1])
    async def test_an_impossible_chunk_is_refused_before_anything_runs(self, engine, chunk):
        seen: list[object] = []
        engine.observer = lambda *call: seen.append(call)
        async with engine.connect() as conn:
            with pytest.raises(rf.ConfigurationError, match=f"chunk must be at least 1, got {chunk}"):
                await conn.stream(sa.select(Author), chunk=chunk)
        assert seen == []

    async def test_a_zero_yield_per_is_refused_not_defaulted(self, engine):
        """`yield_per(0)` reaches the chunk factory as an explicit 0, a bad size —
        it must hit the same guard `fetch_iter(chunk=0)` does rather than silently
        fall back to the stream's `chunk=` the way an unset (None) size does (T4)."""
        async with engine.connect() as conn:
            result = (await conn.stream(sa.select(Author).order_by(Author.id))).yield_per(0)
            with pytest.raises(rf.ConfigurationError, match="chunk must be at least 1"):
                async for _ in result:
                    pass

    async def test_stream_scalars_shorthand(self, engine):
        async with engine.connect() as conn:
            result = await conn.stream_scalars(sa.select(Author).order_by(Author.id))
            assert [a.name async for a in result] == ["ada", "brian", "carol", "dan"]

    async def test_rows_stream_as_rows(self, engine):
        async with engine.connect() as conn:
            result = await conn.stream(sa.select(Author.name, Author.id).order_by(Author.id))
            rows = [row async for row in result]
        assert rows[0].name == "ada"


class TestTheEngineOneShots:
    async def test_execute_scalar_scalars(self, engine):
        assert (await engine.execute(sa.select(Author))).returns_rows is True
        assert await engine.scalar(sa.select(sa.func.count()).select_from(Author)) == 4
        assert len((await engine.scalars(sa.select(Author))).all()) == 4

    async def test_the_result_outlives_the_connection(self, engine):
        """Rows are buffered by the time `execute()` returns, so the scope it
        opened for itself can close under them."""
        result = await engine.execute(sa.select(Author).order_by(Author.id))
        assert [a.name for a in result.scalars().all()] == ["ada", "brian", "carol", "dan"]

    async def test_params_reach_bindparams_either_way(self, engine):
        statement = sa.select(Author).where(Author.id > sa.bindparam("floor"))
        assert len((await engine.execute(statement, {"floor": 2})).all()) == 2
        assert len((await engine.execute(statement, floor=0)).all()) == 4

    async def test_a_returning_write_with_many_parameter_sets_is_committed(self, pg_engine):
        """A list of parameter sets takes the executemany path, which reports
        rather than returns rows. Deciding to commit from `returns_rows` alone
        left this one uncommitted, and the pool's rollback on release discarded
        it — silently, because the executemany path returns no rows to miss.

        postgres only: sqlite3 refuses `executemany` on a statement that returns
        rows at all (`InterfaceError`), so the combination cannot get far enough
        there to be discarded.
        """
        await pg_engine.execute(
            sa.insert(Author.__table__).returning(Author.__table__.c.id),
            [
                {"id": 70, "name": "grace", "active": True},
                {"id": 71, "name": "edsger", "active": True},
            ],
        )
        count = sa.select(sa.func.count()).select_from(Author)
        assert await pg_engine.fetch_one(count) == 6

    async def test_a_one_shot_returning_write_is_committed(self, engine):
        """The other half of the bug above: a *single* parameter set.

        `insert(...).returning(...)` returns rows and is still a write, so
        deciding from `returns_rows` sent it to the non-committing checkout and
        the pool's rollback on release discarded it. `execute()` reaches that
        checkout through `_scope` and `fetch_all()` through `_acquire_for`, so
        both are asserted.

        The rows come back either way, so only persistence can catch this — and
        only on psycopg, whose connection is transactional in its own right.
        """
        table = Author.__table__
        await engine.execute(
            sa.insert(table).values(id=80, name="ada l", active=True).returning(table.c.id)
        )
        await engine.fetch_all(
            sa.insert(table).values(id=81, name="grace h", active=True).returning(table)
        )
        landed = await engine.fetch_all(
            sa.select(Author.id).where(Author.id >= 80).order_by(Author.id)
        )
        assert landed == [80, 81]

    async def test_a_streamed_returning_write_is_committed(self, streamable_engine):
        """`fetch_iter` takes the same checkout and needed the same fix.

        Not on psycopg: postgres will not `DECLARE` a cursor for a write with
        RETURNING, so the statement is refused before it can be discarded
        (`PsycopgDriver.stream`).
        """
        table = Author.__table__
        streamed = streamable_engine.fetch_iter(
            sa.insert(table).values(id=83, name="edsger d", active=True).returning(table)
        )
        assert len([row async for row in streamed]) == 1
        assert await streamable_engine.fetch_one(
            sa.select(Author.name).where(Author.id == 83)
        ) == "edsger d"

    async def test_params_cannot_be_mixed_with_many_parameter_sets(self, engine):
        with pytest.raises(rf.StatementError, match="cannot be combined"):
            await engine.execute(
                sa.insert(Author.__table__),
                [{"id": 72, "name": "z"}],
                active=True,
            )


class TestBothTracksAgree:
    async def test_same_objects_either_way(self, engine):
        """The tracks differ in packaging, never in the values."""
        statement = sa.select(Author).order_by(Author.id)
        async with engine.connect() as conn:
            hot = await conn.fetch_all(statement)
            compat = (await conn.execute(statement)).scalars().all()
        assert hot == compat
        assert all(isinstance(a, Author) for a in hot)

    async def test_scalar_projection_agrees(self, engine):
        statement = sa.select(Author.name, Author.id).order_by(Author.id)
        async with engine.connect() as conn:
            hot = await conn.fetch_all(statement)
            compat = (await conn.execute(statement)).all()
        assert hot == compat


class TestKeysMatchCore:
    """`Result.keys()` are the names Core gives: the compiler's result columns,
    so a repeated name is deduplicated and an unnamed expression is `anon_1`.
    """

    STATEMENTS = {
        "repeated": sa.select(Author.id, Book.id).join(Book),
        "count": sa.select(sa.func.count(Author.id)),
        "cast": sa.select(sa.cast(Author.id, sa.String)),
        "literal": sa.select(sa.literal(1)),
        "exists": sa.select(sa.exists().where(Author.id == 1)),
        "distinct": sa.select(sa.distinct(Author.id)),
        "label": sa.select(Author.id.label("x")),
        "text": sa.select(Author.id, sa.text("'x'")),
        "aliased text": sa.select(sa.text("'x' AS y"), Author.name),
        "text in a compound": sa.union_all(
            sa.select(sa.text("'a'"), Author.id), sa.select(sa.literal_column("'b'"), Author.id)
        ),
        "text in returning": sa.update(Author.__table__)
        .where(Author.id == 1)
        .values(name="ada")
        .returning(sa.text("'x'"), Author.id),
        "returning": sa.update(Author.__table__)
        .where(Author.id == 1)
        .values(name="ada")
        .returning(Author.id, sa.func.lower(Author.name)),
    }

    @pytest.mark.parametrize("name", list(STATEMENTS))
    async def test_keys_equal_cores(self, engine, name):
        statement = self.STATEMENTS[name]
        async with engine.sa_engine.connect() as core:
            expected = list((await core.execute(statement)).keys())
            await core.rollback()
        async with engine.connect() as conn:
            assert list((await conn.execute(statement)).keys()) == expected

    async def test_an_entity_keeps_its_class_name(self, engine):
        """Core has no entity; rowform names it as the ORM does."""
        async with engine.connect() as conn:
            result = await conn.execute(sa.select(Author, Book.id).join(Book))
        assert list(result.keys()) == ["Author", "id"]

    async def test_a_scalar_after_two_entities(self, engine):
        async with engine.connect() as conn:
            result = await conn.execute(sa.select(Author, Book, Book.title).join(Book))
        assert list(result.keys()) == ["Author", "Book", "title"]

    async def test_a_bare_text_column_is_keyed_as_the_driver_names_it(self, engine):
        """The compiler has no name for it; Core takes the driver's, which postgres
        spells `?column?` for an expression with no alias. A text never run before
        on this engine, so the stream has to learn the name before it returns."""
        statement = sa.select(sa.text("'unseen'"), sa.text("2 AS b"), Author.name).where(
            Author.id == sa.bindparam("who")
        )
        async with engine.sa_engine.connect() as core:
            expected = list((await core.execute(statement, {"who": 1})).keys())
        async with engine.connect() as conn:
            streamed = await conn.stream(statement, {"who": 99})
            assert list(streamed.keys()) == expected
            assert await streamed.all() == []
            result = await conn.execute(statement, {"who": 1})
        assert list(result.keys()) == expected
        assert [tuple(row) for row in result] == [("unseen", 2, "ada")]

    async def test_a_stream_that_learnt_its_names_still_takes_a_size(self, engine):
        statement = sa.select(sa.text("'sized'"), Author.id).order_by(Author.id)
        async with engine.connect() as conn:
            streamed = (await conn.stream(statement)).yield_per(1)
            assert [row[1] async for row in streamed] == [1, 2, 3, 4]
            refused = (await conn.stream(sa.select(sa.text("'refused'"), Author.id))).yield_per(0)
            with pytest.raises(rf.ConfigurationError, match="chunk must be at least 1, got 0"):
                await refused.all()
