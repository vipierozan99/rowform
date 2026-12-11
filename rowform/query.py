"""A statement compiled once for one dialect, as a typed handle to run it by."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from sqlalchemy import Select

from .errors import StatementError
from .planner import Plan, plan

R = TypeVar("R")


class CoreQuery(Generic[R]):
    """One statement, compiled for one dialect. It runs as the statement it was
    compiled from, through Core and Core's own cache; the compile is for `.sql` and
    `.entities`, and the type parameter for the rows it hydrates into.
    """

    __slots__ = ("_compiled", "_plan", "dialect", "is_select", "sql")

    def __init__(self, statement: Any, dialect: Any):
        self.dialect = dialect
        compiled = self._compiled = statement.compile(dialect=dialect)
        self.sql: str = compiled.string
        self._plan: Plan | None = plan(statement, compiled) if _returns_rows(statement) else None
        #: A SELECT, as opposed to a write with RETURNING; decides commit.
        self.is_select: bool = bool(getattr(statement, "is_select", False))

    @property
    def statement(self) -> Any:
        return self._compiled.statement

    @property
    def returns_rows(self) -> bool:
        return self._plan is not None

    @property
    def entities(self) -> Plan | None:
        """What the rows hydrate into; None for a write without RETURNING."""
        return self._plan

    def __repr__(self) -> str:
        return f"<CoreQuery {self.sql!r} {self._plan!r}>"


def _returns_rows(statement: Any) -> bool:
    """A SELECT, or a write with RETURNING."""
    return bool(getattr(statement, "is_select", False) or getattr(statement, "_returning", None))


def _one_row(statement: Any) -> Any:
    """`statement` narrowed to `LIMIT 1` where that is safe: a `Select` with no
    limit of its own (a caller's limit may be a bind parameter; a `CoreQuery` is
    already compiled). `_limit_clause` is SQLAlchemy-private.
    """
    if isinstance(statement, Select) and statement._limit_clause is None:
        return statement.limit(1)
    return statement


def _statement(statement: Any) -> Any:
    """A prepared `CoreQuery` runs as the statement it was compiled from."""
    if isinstance(statement, CoreQuery):
        return statement._compiled.statement
    return statement


def _require_rows(statement: Any) -> Any:
    if not _returns_rows(_statement(statement)):
        raise StatementError(
            "this statement produces no rows; hydrating it would return [] and "
            "look like 'nothing matched'. Use execute() for it, or add "
            "returning(...)."
        )
    return statement
