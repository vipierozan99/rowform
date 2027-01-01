"""Decide what a statement's rows mean, from the statement rather than the model.

Columns are matched **by identity** against `selected_columns` — `Column.__eq__`
builds SQL — so `select(User.name, User.id)` can never mis-assign fields. A
model entity is planned only where a whole `FromClause` was selected
(`_raw_columns`, private); `select(User.id, User.name, ...)` listing every
column by hand stays a tuple of scalars, as it does in SQLAlchemy.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import CompoundSelect, FromClause, FromGrouping, TextClause
from sqlalchemy.sql.expression import Join

from .errors import PlanError
from .model import model_for

# One slot of the output tuple, in select order:
#   ("model", model_cls, [(attr_name, ColumnElement), ...], nullable)
#   ("column", ColumnElement)
Entity = tuple[Any, ...]


class Plan:
    """What one statement's rows hydrate into."""

    __slots__ = ("columns", "entities", "wrap")

    def __init__(self, entities: list[Entity], columns: list[Any]):
        self.entities = entities
        self.columns = columns
        # One entity yields that entity, two or more a tuple. Arity alone decides
        # because arity is all a checker can see: `select(User)` and
        # `select(User.name)` are both `Select[X]`.
        self.wrap = len(entities) != 1

    def __repr__(self) -> str:
        # A column by its type, not `str(column)`: that compiles with no dialect.
        parts = [
            e[1].__name__ + ("|None" if e[3] else "")
            if e[0] == "model"
            else type(e[1].type).__name__
            for e in self.entities
        ]
        return f"<Plan {', '.join(parts)}{'' if self.wrap else ' (unwrapped)'}>"


def plan(stmt: Any, compiled: Any = None) -> Plan:
    """Build the entity plan for a `Select`, or for a write with RETURNING.

    `compiled` is the statement compiled for its dialect, whose FROM list this
    reads; without one, `get_final_froms()` compiles it again with no dialect,
    which fails on anything only a dialect can render.
    """
    refuse_orm_classes(stmt)
    columns = _selected(stmt)
    nullable_froms = _nullable_froms(stmt, compiled)
    entity_starts = _entity_starts(stmt)

    entities: list[Entity] = []
    index = 0
    while index < len(columns):
        matched = None
        if index in entity_starts:
            matched = _match_model(entity_starts[index], columns, index, nullable_froms)
            if matched is None:
                _refuse_widened_partial(entity_starts[index])
        if matched is None:
            entities.append(("column", columns[index]))
            index += 1
        else:
            entity, width = matched
            entities.append(entity)
            index += width

    if not entities:
        raise PlanError("a statement must select at least one column")
    return Plan(entities, columns)


def _match_model(
    from_clause: Any, columns: list[Any], index: int, nullable_froms: set[Any]
) -> tuple[Entity, int] | None:
    """Does `from_clause`, selected whole at `index`, yield a model, and how wide is it?
    The element as selected, not its columns' `.table`: that is shared by every model
    over the table.
    """
    model = model_for(from_clause)
    if model is None:
        return None

    declared = type.__getattribute__(model, "__columns__")
    width = len(declared)
    if width != len(list(from_clause._select_iterable)):
        return None

    # By key, in the selected order: an alias proxies the table's columns under the
    # same keys, and a model over a view may declare its fields in another order.
    attr_for = {column.key: attr for attr, column in declared.items()}
    pairs = []
    for column in columns[index : index + width]:
        attr = attr_for.pop(column.key, None)
        if attr is None or from_clause.columns.get(column.key) is not column:
            return None
        pairs.append((attr, column))

    return ("model", model, pairs, from_clause in nullable_froms), width


def _refuse_widened_partial(from_clause: Any) -> None:
    """Raise where a partial model is selected but not its columns alone: Core rebuilds
    the clause without the narrowing in its own `alias()`, and when unpickling.
    """
    model = model_for(from_clause)
    if model is not None and type.__getattribute__(model, "__rowform_partial__"):
        raise PlanError(
            f"this statement selects every column of {model.__name__}'s table, and "
            f"{model.__name__} is partial. Use `rf.alias({model.__name__})` rather than "
            f"SQLAlchemy's alias, and build the statement rather than unpickling it."
        )


def _selected(stmt: Any) -> list[Any]:
    """`selected_columns`, with each bare `text()` element back in its slot: the
    collection leaves them out, but the driver returns them.
    """
    selected = list(
        stmt.selected_columns if getattr(stmt, "is_select", False) else stmt.exported_columns
    )
    raw = _raw(stmt)
    if not any(isinstance(element, TextClause) for element in raw):
        return selected
    remaining = iter(selected)
    columns: list[Any] = []
    for element in raw:
        if isinstance(element, TextClause):
            columns.append(element)
        elif isinstance(element, FromClause):
            columns.extend(next(remaining) for _ in element._select_iterable)
        else:
            columns.append(next(remaining))
    return columns


def _raw(stmt: Any) -> Any:
    """The select list as written: `_raw_columns` (a compound's first select's), or
    `_returning` for a write.
    """
    if isinstance(stmt, CompoundSelect):
        return _raw(stmt.selects[0])
    return _own_raw(stmt)


def _own_raw(stmt: Any) -> Any:
    """`_raw`, but nothing for a compound: its rows are columns whatever its selects
    name, as in SQLAlchemy."""
    raw = getattr(stmt, "_raw_columns", None)
    if raw is None:
        raw = getattr(stmt, "_returning", ()) or ()
    return raw


def refuse_orm_classes(stmt: Any) -> None:
    """Raise for an ORM class (or an `aliased()` one) selected whole: its table, annotated.
    The statement is typed by the class, and rowform has only its columns to give.
    """
    for element in _own_raw(stmt):
        if "parententity" in element._annotations and isinstance(element, FromClause):
            name = element._annotations["parententity"].class_.__name__
            raise PlanError(
                f"{name} is an ORM class, and rowform does not build ORM instances. "
                f"Select a rowform model declared over its table (`__table__ = "
                f"{name}.__table__`), or its columns, or `{name}.__table__` itself."
            )


def _entity_starts(stmt: Any) -> dict[int, Any]:
    """Each from clause selected whole, by the index of its first column. Only the raw
    select list (`_raw_columns`, or `_returning` for a write) can tell a model
    from a hand-listed full column set.
    """
    starts: dict[int, Any] = {}
    index = 0
    for element in _own_raw(stmt):
        if isinstance(element, FromClause):
            starts[index] = element
            index += len(list(element._select_iterable))
        else:
            index += 1
    return starts


def _nullable_froms(stmt: Any, compiled: Any) -> set[Any]:
    """Every from clause reachable only through an OUTER join; an all-NULL
    run of its columns hydrates to `None` rather than an object full of `None`s.
    The clauses and not their `id()`s: a table annotated with its model is another
    object, equal to the table, and the FROM list may hold either.
    """
    marked: set[Any] = set()
    # A write with RETURNING has no joins and no `get_final_froms`.
    if not hasattr(stmt, "get_final_froms"):
        return marked

    def leaves(clause: Any, into: set[Any]) -> None:
        clause = _ungrouped(clause)
        if isinstance(clause, Join):
            leaves(clause.left, into)
            leaves(clause.right, into)
        else:
            into.add(clause)

    def walk(clause: Any) -> None:
        clause = _ungrouped(clause)
        if not isinstance(clause, Join):
            return
        walk(clause.left)
        walk(clause.right)
        if clause.isouter or clause.full:
            leaves(clause.right, marked)
        if clause.full:
            leaves(clause.left, marked)

    froms = stmt.get_final_froms() if compiled is None else compiled.compile_state.froms
    for from_clause in froms:
        walk(from_clause)
    return marked


def _ungrouped(clause: Any) -> Any:
    """A join nested on the right, `a JOIN (b JOIN c)`, arrives in the parentheses
    SQLAlchemy renders around it."""
    while isinstance(clause, FromGrouping):
        clause = clause.element
    return clause
