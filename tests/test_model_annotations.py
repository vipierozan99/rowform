"""Models declared in a module without `from __future__ import annotations`.

Every other test module has that import, which hands the metaclass a dict of strings.
Without it Python 3.14 (PEP 649) hands it a function instead, and 3.11 to 3.13 real
objects. Do not add the import here.
"""

import dataclasses
import enum
import inspect
import sys

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Mapped

import rowform as rf


class Base(rf.Base):
    metadata = sa.MetaData()


class Stamped(Base):
    """A mixin: no `__tablename__`, so it has fields and no table."""

    revision: Mapped[int] = rf.mapped_column(default=1, init=False)


def test_this_module_has_no_future_import():
    assert "annotations" not in globals()


@pytest.mark.parametrize("options", [{}, {"slots": True}, {"frozen": True}, {"kw_only": True}])
def test_a_model_has_its_columns_and_fields(options):
    class User(rf.Base, **options):
        metadata = sa.MetaData()
        __tablename__ = "users"

        id: Mapped[int] = rf.mapped_column(primary_key=True)
        name: Mapped[str | None]

    assert User.__table__.c.keys() == ["id", "name"]
    assert isinstance(User.id.type, sa.Integer)
    assert User.id.primary_key
    assert isinstance(User.name.type, sa.String)
    assert User.name.nullable
    assert [(f.name, f.type) for f in dataclasses.fields(User)] == [
        ("id", int),
        ("name", str | None),
    ]

    user = User(id=1, name="ada")
    assert user == User(id=1, name="ada")
    assert hasattr(user, "__dict__") is not options.get("slots", False)
    if options.get("frozen"):
        with pytest.raises(dataclasses.FrozenInstanceError):
            user.name = "brian"
    if options.get("kw_only"):
        with pytest.raises(TypeError):
            User(1, "ada")


def test_fields_are_inherited_from_a_mixin():
    class Post(Stamped):
        __tablename__ = "posts"
        id: Mapped[int] = rf.mapped_column(primary_key=True)

    class Page(Stamped):
        __tablename__ = "pages"
        id: Mapped[int] = rf.mapped_column(primary_key=True)

    assert Post.__table__.c.keys() == Page.__table__.c.keys() == ["revision", "id"]
    assert Post.revision is not Page.revision
    assert Post(id=1).revision == 1


def test_a_model_over_a_selectable():
    source = sa.table("t", sa.column("id", sa.Integer), sa.column("title", sa.String))

    class Row(Base):
        __table__ = sa.select(source).subquery()
        id: Mapped[int]
        title: Mapped[str]

    assert Row.title is Row.__table__.c.title
    assert Row(1, "x").title == "x"


def test_a_model_over_a_selectable_inherits_from_a_mixin():
    source = sa.table("t", sa.column("id", sa.Integer), sa.column("revision", sa.BigInteger))

    class Row(Stamped):
        __table__ = source
        id: Mapped[int] = rf.mapped_column(default=0)

    assert Row.revision is source.c.revision
    assert Row(5) == Row(id=5)
    assert Row(5).revision == 1


def test_a_quoted_annotation_is_resolved():
    class Node(Base):
        __tablename__ = "nodes"
        id: Mapped["int"] = rf.mapped_column(primary_key=True)
        label: "Mapped[str | None]"

    assert isinstance(Node.id.type, sa.Integer)
    assert isinstance(Node.label.type, sa.String)
    assert Node.label.nullable


def test_an_annotation_naming_a_class_from_the_body():
    class Job(Base):
        class State(enum.Enum):
            DONE = "done"

        __tablename__ = "jobs"
        id: Mapped[int] = rf.mapped_column(primary_key=True)
        state: Mapped[State]

    assert Job.state.type.enum_class is Job.State


@pytest.mark.skipif(sys.version_info < (3, 14), reason="annotation formats are new in 3.14")
def test_every_annotation_format_gives_the_field_types():
    """The class body's own annotate function would still say `Mapped[int]`."""
    from annotationlib import Format

    class Item(Base):
        __tablename__ = "items"
        id: Mapped[int] = rf.mapped_column(primary_key=True)

    assert inspect.get_annotations(Item) == {"id": int}
    assert inspect.get_annotations(Item, format=Format.STRING) == {"id": "int"}
