"""A model over an existing table: `Mapped[X]` must admit what the column yields."""

from __future__ import annotations

import datetime as dt
import decimal
import enum
import uuid
from collections.abc import Sequence
from typing import Annotated, Any, Literal, NewType, Protocol, TypedDict

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql as pg
from sqlalchemy.orm import Mapped

import rowform as rf


class Color(enum.Enum):
    red = "red"


class Shade(enum.StrEnum):
    dark = "dark"


class Payload(TypedDict):
    a: int


class Named(Protocol):
    name: str


class Tags(sa.TypeDecorator[list[str]]):
    """Yields a list from a VARCHAR, and for NULL too."""

    impl = sa.String
    cache_ok = True

    def process_result_value(self, value, dialect):
        return value.split(",") if value else []


class Odd(sa.String):
    """A subclass may yield anything."""


UserId = NewType("UserId", int)


def declare(annotation: Any, column_type: Any, *, nullable: bool = False) -> Any:
    table = sa.Table("t", sa.MetaData(), sa.Column("x", column_type, nullable=nullable))

    # Called, not a class statement: `annotation` is a value a string could not name.
    return type(rf.Base)(
        "Model", (rf.Base,), {"__table__": table, "__annotations__": {"x": Mapped[annotation]}}
    )


@pytest.mark.parametrize(
    ("annotation", "column_type"),
    [
        (int, sa.BigInteger()),
        (float, sa.Integer()),
        (float, sa.Float()),
        (dt.date, sa.DateTime()),
        (decimal.Decimal, sa.Numeric()),
        (float, sa.Numeric(asdecimal=False)),
        (uuid.UUID, sa.Uuid()),
        (str, sa.Uuid(as_uuid=False)),
        (Color, sa.Enum(Color)),
        (str, sa.Enum(Shade)),
        (Literal["a", "b"], sa.String()),
        (UserId, sa.Integer()),
        (Annotated[int, "doc"], sa.Integer()),
        (int | str, sa.String()),
        (list[int], pg.ARRAY(sa.Integer)),
        (Sequence[int], pg.ARRAY(sa.Integer)),
        (tuple[int, ...], pg.ARRAY(sa.Integer, as_tuple=True)),
        (Any, sa.String()),
        (object, sa.String()),
        (Named, sa.String()),
        # Not known: whatever is declared is believed.
        (dict[str, Any], sa.JSON()),
        (Payload, pg.JSONB()),
        (str, pg.INET()),
        (list[str], Tags()),
        (bytes, Odd()),
        (dict[str, Any], sa.String().with_variant(pg.JSONB(), "postgresql")),
    ],
    ids=str,
)
def test_accepted(annotation, column_type):
    declare(annotation, column_type)


@pytest.mark.parametrize(
    ("annotation", "column_type", "yields"),
    [
        (int, sa.Text(), "str"),
        (str, sa.Integer(), "int"),
        (bool, sa.Integer(), "int"),
        (float, sa.Numeric(), "Decimal"),
        (decimal.Decimal, sa.Float(), "float"),
        (dt.datetime, sa.Date(), "date"),
        (str, sa.Uuid(), "UUID"),
        (Shade, sa.String(), "str"),
        (Literal[1, 2], sa.String(), "str"),
        (UserId, sa.String(), "str"),
        (int | bytes, sa.String(), "str"),
        (str, pg.ARRAY(sa.Integer), "list"),
    ],
    ids=str,
)
def test_refused(annotation, column_type, yields):
    with pytest.raises(rf.DeclarationError, match=rf"Model\.x is Mapped.* values are {yields}"):
        declare(annotation, column_type)


class TestNullable:
    def test_a_nullable_column_needs_none(self):
        with pytest.raises(rf.DeclarationError, match="nullable"):
            declare(str, sa.String(), nullable=True)
        with pytest.raises(rf.DeclarationError, match="nullable"):
            declare(dict[str, Any], sa.JSON(), nullable=True)

    @pytest.mark.parametrize("annotation", [str | None, Any, object])
    def test_what_admits_none(self, annotation):
        declare(annotation, sa.String(), nullable=True)

    def test_none_over_a_not_null_column_is_only_wider(self):
        declare(str | None, sa.String())

    def test_a_decorator_may_replace_null(self):
        declare(list[str], Tags(), nullable=True)


def test_what_is_computed_is_believed():
    """Core types `sum(bigint)` as its argument; postgres returns a Decimal."""
    numbers = sa.table("numbers", sa.column("n", sa.BigInteger))
    total = sa.select(sa.func.sum(numbers.c.n).label("n"))

    class OverSubquery(rf.Base):
        __table__ = total.subquery()
        n: Mapped[decimal.Decimal]

    class OverView(rf.Base):
        __table__ = rf.view("totals", sa.MetaData(), total)
        n: Mapped[decimal.Decimal]

    assert OverSubquery(n=decimal.Decimal(1)).n == OverView(n=decimal.Decimal(1)).n


def test_an_inherited_field_is_checked():
    class Stamped(rf.Base):
        at: Mapped[dt.datetime]

    with pytest.raises(rf.DeclarationError, match=r"Over\.at is Mapped\[datetime\]"):

        class _Over(Stamped):
            __table__ = sa.Table("o", sa.MetaData(), sa.Column("at", sa.Date, nullable=False))


def test_the_error_names_the_field_and_the_column():
    table = sa.Table("t", sa.MetaData(), sa.Column("full_name", sa.Text, nullable=False))

    with pytest.raises(rf.DeclarationError, match=r"_Person\.name .*'full_name' is Text\(\)"):

        class _Person(rf.Base):
            __table__ = table
            name: Mapped[int] = rf.mapped_column("full_name")
