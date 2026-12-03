"""Compile a statement once with SQLAlchemy, then run it on the raw driver.

A `CoreQuery` holds the compiled SQL, the recipe for turning keyword arguments
into the driver's parameter shape, and (after the first execute) the generated
hydrator. `fetch_all` builds and caches one per structural cache key.
"""

from __future__ import annotations

import logging
from typing import Any, Generic, TypeVar

from sqlalchemy import Select
from sqlalchemy.engine.result import SimpleResultMetaData

from .compile import compile_hydrator
from .errors import PlanError
from .planner import Plan, plan

_LOG = logging.getLogger("rowform")

R = TypeVar("R")


class CoreQuery(Generic[R]):
    """One statement, compiled for one dialect."""

    __slots__ = (
        "_collected",
        "_compiled",
        "_expanding",
        "_hydrate",
        "_keys",
        "_metadata",
        "_plan",
        "_positional",
        "dialect",
        "is_select",
        "sql",
    )

    def __init__(self, statement: Any, dialect: Any):
        #: Kept so an engine can refuse a `CoreQuery` compiled for another driver.
        self.dialect = dialect
        # Compiled *with* the cache key, or `bind()` could not substitute another
        # statement's literals (`extracted_parameters`).
        cache_key = statement._generate_cache_key()
        # What `.params()` set lives on the cache key, not in the statement's bind
        # parameters, and a statement compiled with its key does not keep it.
        self._collected = cache_key.params if cache_key is not None else None
        compiled = self._compiled = (
            statement.compile(dialect=dialect, cache_key=cache_key)
            if cache_key is not None
            else statement.compile(dialect=dialect)
        )
        # For an expanding statement this holds a POSTCOMPILE placeholder; `bind()`
        # returns the executable string.
        self.sql: str = compiled.string
        self._positional: bool = dialect.positional
        self._keys: tuple[str, ...] = tuple(compiled.positiontup or ())
        self._expanding: bool = bool(
            compiled.post_compile_params or compiled.literal_execute_params
        )
        self._plan: Plan | None = plan(statement) if _returns_rows(statement) else None
        self._hydrate: Any = None
        self._metadata: Any = None
        #: A SELECT, as opposed to a write with RETURNING; decides commit and streaming.
        self.is_select: bool = bool(getattr(statement, "is_select", False))
        _LOG.debug("compiled: %s", self.sql)

    @property
    def returns_rows(self) -> bool:
        return self._plan is not None

    @property
    def result_metadata(self) -> Any:
        """Column labels for `execute()`'s `Result`, built once per statement.
        `SimpleResultMetaData` is SQLAlchemy-private.
        """
        metadata = self._metadata
        if metadata is None:
            from .result import keys_for

            if self._plan is None:
                raise PlanError("this statement returns no rows; it has no result metadata")
            metadata = self._metadata = SimpleResultMetaData(keys_for(self._plan))
        return metadata

    @property
    def entities(self) -> Plan | None:
        """What the rows hydrate into; None for a write without RETURNING."""
        return self._plan

    def bind(
        self, params: dict[str, Any] | None = None, extracted: Any = None
    ) -> tuple[str, Any]:
        """Keyword arguments -> `(sql, parameters)` in the driver's own shape.

        `extracted` is the *calling* statement's cache key and is required for a
        query that came out of the cache: statements differing only in literals share
        one compiled object, so without it `values(id=51)` would silently run with the
        first statement's `50`. Values go through SQLAlchemy's bind processors, an
        expanding `IN` is rewritten into the SQL string, and the shape (tuple or dict)
        follows the dialect's paramstyle. Positional order always comes from
        `positiontup`, never from the caller.
        """
        compiled = self._compiled
        literals, collected = None, self._collected
        if extracted is not None:
            literals, collected = extracted.bindparams, extracted.params
        if collected:
            params = {**collected, **(params or {})}
        values = compiled.construct_params(
            params or None, extracted_parameters=literals, escape_names=False
        )

        if self._expanding:
            state = compiled._process_parameters_for_postcompile(values)
            return state.statement, self._shape(
                state.parameters,
                {**compiled._bind_processors, **state.processors},
                tuple(state.positiontup or ()),
            )

        return self.sql, self._shape(values, compiled._bind_processors, self._keys)

    def _shape(self, values: dict[str, Any], processors: Any, keys: tuple[str, ...]) -> Any:
        if self._positional:
            return tuple(
                processors[key](values[key]) if key in processors else values[key]
                for key in keys
            )
        escaped = self._compiled.escaped_bind_names
        return {
            escaped.get(key, key) if escaped else key: (
                processors[key](value) if key in processors else value
            )
            for key, value in values.items()
        }

    def hydrator(self, dialect: Any, description: Any) -> Any:
        """The generated `rows -> list` function, built on first use and cached: the
        result processors need the DBAPI type codes the driver reports.
        """
        hydrate = self._hydrate
        if hydrate is None:
            assert self._plan is not None
            hydrate = self._hydrate = compile_hydrator(
                self._plan, dialect, [column[1] for column in description]
            )
        return hydrate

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
