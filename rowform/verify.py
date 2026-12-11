"""`Engine(verify_cache=True)`: a cache hit checked against a fresh compile.

A hit reuses the first statement's SQL, bind handling and row decoding, on the
word of SQLAlchemy's structural cache key. Where a construct or a type keeps
state the key leaves out, the hit is wrong and nothing says so. Compiling the
statement that hit and comparing the two says so; it costs a compile per
statement, which is a test suite's price and not a service's.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.types import TypeEngine

from .errors import CacheMismatchError
from .planner import plan


def verify(held: Any, held_plan: Any, statement: Any) -> None:
    """Raise unless `held`, the compiled statement Core's cache answered `statement`
    with, given this statement's literals, is what `statement` compiled on its own
    would run and return.
    """
    cache_key = statement._generate_cache_key()
    options: dict[str, Any] = {
        "column_keys": held.column_keys,
        "for_executemany": held.for_executemany,
    }
    if held.schema_translate_map:
        options["schema_translate_map"] = held.schema_translate_map
    own = statement.compile(dialect=held.dialect, **options)
    if held.string != own.string:
        _mismatch(own, f"the cached SQL is\n{held.string}")
    # `_check=False`: a `bindparam()` with no value yet is the call's to supply.
    theirs = held.construct_params(extracted_parameters=cache_key.bindparams, _check=False)
    ours = own.construct_params(_check=False)
    for name, value in ours.items():
        if not _same(theirs.get(name), value):
            _mismatch(
                own,
                f"bind parameter {name!r} would be sent as {theirs.get(name)!r}, "
                f"not {value!r}: its value is not in the cache key",
            )
    types = {name: bind.type for bind, name in held.bind_names.items()}
    for bind, name in own.bind_names.items():
        if (difference := _type_difference(types[name], bind.type)) is not None:
            _mismatch(own, f"the type of bind parameter {name!r} differs in {difference}")
    for theirs_column, ours_column in zip(held._result_columns, own._result_columns):
        difference = _type_difference(theirs_column.type, ours_column.type)
        if difference is not None:
            _mismatch(own, f"the type of column {ours_column.keyname!r} differs in {difference}")
    own_plan = plan(statement, own)
    if _shape(held_plan) != _shape(own_plan):
        _mismatch(own, f"the cached rows are {held_plan!r}, not {own_plan!r}")


def _shape(plan: Any) -> list[tuple[Any, ...]] | None:
    """What decides how rows hydrate beyond their columns' types, compared above:
    which runs of columns are which model, and whether an outer join may null one.
    None for a write without RETURNING."""
    if plan is None:
        return None
    return [(e[0], e[1], e[3]) if e[0] == "model" else ("column",) for e in plan.entities]


def _mismatch(compiled: Any, what: str) -> None:
    raise CacheMismatchError(
        f"a cached statement was reused for one it does not match: {what}\n"
        f"The statement that hit the cache compiles to\n{compiled.string}\n"
        f"Something that decides its SQL or its values is missing from SQLAlchemy's "
        f"cache key: a construct with inherit_cache = True, or a type with "
        f"cache_ok = True, that keeps state the key does not hold."
    )


def _type_difference(held: Any, own: Any) -> str | None:
    """The first attribute in which two types differ, as text, or None. All of a
    type's state is compared, not its cache key: state the key leaves out is what
    this is looking for.
    """
    if held is own:
        return None
    if type(held) is not type(own):
        return f"class: {type(held).__name__} against {type(own).__name__}"
    theirs, ours = vars(held), vars(own)
    # In definition order, not a set's: the same fault names the same attribute.
    for name in [name for name in theirs if name in ours]:
        a, b = theirs[name], ours[name]
        if isinstance(a, TypeEngine) and isinstance(b, TypeEngine):
            if (inner := _type_difference(a, b)) is not None:
                return f"{name}.{inner}"
        elif type(a) is type(b) and type(a).__module__.startswith("sqlalchemy."):
            # SQLAlchemy's own per-instance machinery (a comparator container),
            # memoised on the type; never equal and never the application's state.
            continue
        elif not _same(a, b):
            return f"`{name}`: {a!r} against {b!r}"
    return None


def _same(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 -- an `==` that builds SQL or raises is "not equal"
        return False
