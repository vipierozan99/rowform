"""`rf.row()`: selected columns into a class that is not a model."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeAlias, TypeVar, overload

from sqlalchemy.sql.expression import ClauseList
from sqlalchemy.sql.roles import ColumnsClauseRole, TypedColumnsClauseRole

from .errors import DeclarationError

#: Where the class is recorded, as an annotation: in Core's cache key, like a model.
ROW_KEY = "rowform_row"

T = TypeVar("T")
A = TypeVar("A")
B = TypeVar("B")
C = TypeVar("C")
D = TypeVar("D")
E = TypeVar("E")
F = TypeVar("F")
G = TypeVar("G")
H = TypeVar("H")
I = TypeVar("I")
J = TypeVar("J")

_X = TypeVar("_X")
_Column: TypeAlias = TypedColumnsClauseRole[_X] | type[_X]

# One overload per arity: a `TypeVarTuple` cannot say "a column of each".


@overload
def row(make: Callable[[A], T], a: _Column[A], /) -> type[T]: ...


@overload
def row(make: Callable[[A, B], T], a: _Column[A], b: _Column[B], /) -> type[T]: ...


@overload
def row(
    make: Callable[[A, B, C], T], a: _Column[A], b: _Column[B], c: _Column[C], /
) -> type[T]: ...


@overload
def row(
    make: Callable[[A, B, C, D], T], a: _Column[A], b: _Column[B], c: _Column[C], d: _Column[D], /
) -> type[T]: ...


@overload
def row(
    make: Callable[[A, B, C, D, E], T],
    a: _Column[A],
    b: _Column[B],
    c: _Column[C],
    d: _Column[D],
    e: _Column[E],
    /,
) -> type[T]: ...


@overload
def row(
    make: Callable[[A, B, C, D, E, F], T],
    a: _Column[A],
    b: _Column[B],
    c: _Column[C],
    d: _Column[D],
    e: _Column[E],
    f: _Column[F],
    /,
) -> type[T]: ...


@overload
def row(
    make: Callable[[A, B, C, D, E, F, G], T],
    a: _Column[A],
    b: _Column[B],
    c: _Column[C],
    d: _Column[D],
    e: _Column[E],
    f: _Column[F],
    g: _Column[G],
    /,
) -> type[T]: ...


@overload
def row(
    make: Callable[[A, B, C, D, E, F, G, H], T],
    a: _Column[A],
    b: _Column[B],
    c: _Column[C],
    d: _Column[D],
    e: _Column[E],
    f: _Column[F],
    g: _Column[G],
    h: _Column[H],
    /,
) -> type[T]: ...


@overload
def row(
    make: Callable[[A, B, C, D, E, F, G, H, I], T],
    a: _Column[A],
    b: _Column[B],
    c: _Column[C],
    d: _Column[D],
    e: _Column[E],
    f: _Column[F],
    g: _Column[G],
    h: _Column[H],
    i: _Column[I],
    /,
) -> type[T]: ...


@overload
def row(
    make: Callable[[A, B, C, D, E, F, G, H, I, J], T],
    a: _Column[A],
    b: _Column[B],
    c: _Column[C],
    d: _Column[D],
    e: _Column[E],
    f: _Column[F],
    g: _Column[G],
    h: _Column[H],
    i: _Column[I],
    j: _Column[J],
    /,
) -> type[T]: ...


# Past ten the columns are not checked. Eleven are required, or this would accept what the
# others refuse.
@overload
def row(
    make: Callable[..., T],
    a: Any,
    b: Any,
    c: Any,
    d: Any,
    e: Any,
    f: Any,
    g: Any,
    h: Any,
    i: Any,
    j: Any,
    k: Any,
    /,
    *more: Any,
) -> type[T]: ...


def row(make: Any, /, *columns: Any) -> Any:
    """Several selected columns as one object: `select(rf.row(Summary, User.name,
    func.count()))` yields `Summary(name, count)`. The columns are the class's positional
    arguments, in order; one may be a model. Declared as returning `type[T]` so that the
    `select()` infers as it does for a model, as `alias()` does.
    """
    if not isinstance(make, type):
        # A function made per call would be a new entry in Core's statement cache each time.
        raise DeclarationError(f"row() needs a class to build, not {make!r}")
    if not columns:
        raise DeclarationError(f"row({make.__name__}) needs at least one column")
    listed = ClauseList(*columns, _literal_as_text_role=ColumnsClauseRole, group=False)
    if any(ROW_KEY in clause._annotations for clause in listed.clauses):
        raise DeclarationError(f"row({make.__name__}) cannot take another row() as an argument")
    return listed._annotate({ROW_KEY: make})
