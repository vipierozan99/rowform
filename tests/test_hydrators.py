"""Codegen: what the generated hydrator does, and what it costs.

These tests read the generated source. That is on purpose — the source is
attached to the function as `__source__` precisely so the codegen is inspectable
rather than magic, and the properties that make it fast (one UNPACK_SEQUENCE per
row, `append` bound once, plain attribute stores rather than `setattr`) are only
observable there.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import Author, Book
from sqlalchemy.orm import Mapped

import rowform as rf


def build(statement):
    p = rf.plan(statement)
    return p, rf.compile_hydrator(p, len(p.columns))


class TestShape:
    def test_a_whole_model_is_not_wrapped(self):
        _, hydrate = build(sa.select(Author))
        [author] = hydrate([(1, "ada", True)])
        assert isinstance(author, Author)
        assert (author.id, author.name, author.active) == (1, "ada", True)

    def test_two_models_become_a_tuple_each(self):
        _, hydrate = build(sa.select(Author, Book).join(Book))
        [(author, book)] = hydrate([(1, "ada", 1, 10, 1, "structures")])
        assert isinstance(author, Author)
        assert isinstance(book, Book)
        assert book.title == "structures"

    def test_model_plus_scalar(self):
        _, hydrate = build(sa.select(Author, Book.title).join(Book))
        [(author, title)] = hydrate([(1, "ada", 1, "structures")])
        assert author.name == "ada"
        assert title == "structures"

    def test_a_single_scalar_is_unwrapped_like_a_single_model(self):
        _, hydrate = build(sa.select(sa.func.count()).select_from(Author))
        assert hydrate([(5,)]) == [5]

    def test_a_single_scalar_row_is_not_nested(self):
        """The trailing comma in the generated `for f0, in rows:` is what makes
        this work; without it f0 would bind the whole row tuple and every value
        would come back as a 1-tuple."""
        _, hydrate = build(sa.select(Author.name))
        assert hydrate([("ada",), ("brian",)]) == ["ada", "brian"]

    def test_empty_input(self):
        _, hydrate = build(sa.select(Author))
        assert hydrate([]) == []


class TestOuterJoins:
    def test_an_all_null_entity_becomes_none(self):
        _, hydrate = build(sa.select(Author, Book).outerjoin(Book))
        [(author, book)] = hydrate([(4, "dan", 1, None, None, None)])
        assert author.name == "dan"
        assert book is None, "a missing match is None, not an object of Nones"

    def test_a_partially_null_entity_still_builds(self):
        _, hydrate = build(sa.select(Author, Book).outerjoin(Book))
        [(_, book)] = hydrate([(1, "ada", 1, 10, None, None)])
        assert isinstance(book, Book)
        assert book.id == 10

    def test_an_inner_joined_entity_is_not_null_checked(self):
        _, hydrate = build(sa.select(Author, Book).join(Book))
        assert " is None" not in hydrate.__source__

    def test_a_missing_match_is_read_from_its_key(self):
        """A type may decode NULL to a value, so only the key is trusted to say the
        row is absent, as in the ORM."""
        _, hydrate = build(sa.select(Author, Book).outerjoin(Book))
        [(_, book)] = hydrate([(4, "dan", True, None, None, "<missing>")])
        assert book is None

    @pytest.mark.parametrize(
        "books",
        [
            pytest.param(lambda: rf.alias(Book, "b"), id="alias"),
            pytest.param(lambda: rf.alias(Book, of=sa.select(Book).subquery("s")), id="subquery"),
        ],
    )
    def test_the_key_survives_an_alias(self, books):
        books = books()
        statement = sa.select(Author, books).outerjoin(books, books.author_id == Author.id)
        _, hydrate = build(statement)
        [(_, book)] = hydrate([(4, "dan", True, None, None, "<missing>")])
        assert book is None

    def test_a_composite_key_is_absent_only_when_all_of_it_is(self):
        class Local(rf.Base):
            metadata = sa.MetaData()

        class Parent(Local):
            __tablename__ = "parent"
            id: Mapped[int] = rf.mapped_column(primary_key=True)

        class Edge(Local):
            __tablename__ = "edge"
            parent_id: Mapped[int] = rf.mapped_column(sa.ForeignKey("parent.id"), primary_key=True)
            seq: Mapped[int] = rf.mapped_column(primary_key=True)
            label: Mapped[str]

        _, hydrate = build(sa.select(Parent, Edge).outerjoin(Edge))
        [(_, missing), (_, partial)] = hydrate([(1, None, None, "x"), (1, None, 3, None)])
        assert missing is None
        assert isinstance(partial, Edge)
        assert partial.seq == 3

    def test_a_model_with_no_key_is_absent_only_when_every_column_is(self):
        class Local(rf.Base):
            metadata = sa.MetaData()

        class Parent(Local):
            __tablename__ = "parent"
            id: Mapped[int] = rf.mapped_column(primary_key=True)

        class Note(rf.Base):
            metadata = Local.metadata
            __table__ = sa.Table(
                "notes",
                Local.metadata,
                sa.Column("parent_id", sa.ForeignKey("parent.id")),
                sa.Column("text", sa.String),
            )
            parent_id: Mapped[int | None]
            text: Mapped[str | None]

        _, hydrate = build(sa.select(Parent, Note).outerjoin(Note))
        [(_, missing), (_, unkeyed)] = hydrate([(1, None, None), (1, None, "x")])
        assert missing is None
        assert isinstance(unkeyed, Note)


class TestGeneratedSource:
    def test_source_is_attached_for_inspection(self):
        _, hydrate = build(sa.select(Author))
        assert hydrate.__source__.startswith("def _hydrate(rows):")

    def test_the_row_is_unpacked_by_the_for_statement(self):
        _, hydrate = build(sa.select(Author))
        assert "for f0, f1, f2, in rows:" in hydrate.__source__

    def test_append_is_bound_once_outside_the_loop(self):
        _, hydrate = build(sa.select(Author))
        lines = hydrate.__source__.splitlines()
        assert lines[2].strip() == "append = out.append"

    def test_fields_are_plain_attribute_stores(self):
        """PEP 659 quickens `obj.x = v` into a cached STORE_ATTR; routing through
        `setattr` or a descriptor defeats that inline cache."""
        _, hydrate = build(sa.select(Author))
        assert "setattr" not in hydrate.__source__
        assert "o0.name = f1" in hydrate.__source__


def test_a_slotted_model_hydrates():
    """The hydrator fills instances with `object.__new__` plus plain attribute
    stores; a slotted model has no `__dict__` slot for those, so this checks the
    stores land in the slots rather than raising."""

    class Base(rf.Base):
        metadata = sa.MetaData()

    class Slotted(Base, slots=True):
        __tablename__ = "slotted_hydrate"
        id: Mapped[int] = rf.mapped_column(primary_key=True)
        name: Mapped[str]
        active: Mapped[bool]

    _, hydrate = build(sa.select(Slotted))
    [row] = hydrate([(1, "ada", True)])
    assert isinstance(row, Slotted)
    assert (row.id, row.name, row.active) == (1, "ada", True)


@pytest.mark.parametrize("slots", [False, True])
def test_a_frozen_model_hydrates(slots):
    """A frozen dataclass refuses attribute stores, so its fields are set the way
    the dataclass's own `__init__` sets them."""

    class Base(rf.Base):
        metadata = sa.MetaData()

    class Frozen(Base, frozen=True, slots=slots):
        __tablename__ = "frozen_hydrate"
        id: Mapped[int] = rf.mapped_column(primary_key=True)
        name: Mapped[str]

    _, hydrate = build(sa.select(Frozen))
    [row] = hydrate([(1, "ada")])
    assert row == Frozen(id=1, name="ada")
    assert hash(row) == hash(Frozen(id=1, name="ada"))


def test_a_description_of_the_wrong_width_is_refused():
    """Rather than mis-assign fields: Core's account of the result is the authority,
    and if it disagrees with the plan something is wrong upstream."""
    p = rf.plan(sa.select(Author))
    with pytest.raises(ValueError, match="refusing to hydrate"):
        rf.compile_hydrator(p, 2)
