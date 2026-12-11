"""Compile a statement once with SQLAlchemy, then run it on the raw driver.

A `CoreQuery` holds the compiled SQL, the recipe for turning keyword arguments
into the driver's parameter shape, and (after the first execute) the generated
hydrator. `fetch_all` builds and caches one per structural cache key.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

from sqlalchemy import Select
from sqlalchemy.engine.default import DefaultExecutionContext
from sqlalchemy.engine.result import SimpleResultMetaData
from sqlalchemy.sql import compiler

from .compile import compile_hydrator
from .errors import PlanError, StatementError, UnsupportedError
from .planner import Plan, plan

_LOG = logging.getLogger("rowform")

R = TypeVar("R")


class CoreQuery(Generic[R]):
    """One statement, compiled for one dialect."""

    __slots__ = (
        "_codes",
        "_collected",
        "_column_keys",
        "_compiled",
        "_described",
        "_expanding",
        "_for_many",
        "_hydrate",
        "_keys",
        "_metadata",
        "_names",
        "_plan",
        "_positional",
        "_prefetch",
        "_schema_map",
        "_translates",
        "_variants",
        "_writes",
        "dialect",
        "is_select",
        "needs_names",
        "sql",
    )

    def __init__(
        self,
        statement: Any,
        dialect: Any,
        column_keys: tuple[str, ...] | None = None,
        schema_map: Any = None,
        for_executemany: bool = False,
    ):
        #: Kept so an engine can refuse a `CoreQuery` compiled for another driver.
        self.dialect = dialect
        # Compiled *with* the cache key, or `bind()` could not substitute another
        # statement's literals (`extracted_parameters`). `column_keys`, as Core
        # passes them, limit an INSERT/UPDATE to the columns the caller supplies.
        cache_key = statement._generate_cache_key()
        # What `.params()` set lives on the cache key, not in the statement's bind
        # parameters, and a statement compiled with its key does not keep it.
        self._collected = cache_key.params if cache_key is not None else None
        # The engine's `enable_from_linting`, as Core's execute applies it: a
        # cartesian product warns once per compiled shape.
        linting = dialect.compiler_linting | compiler.WARN_LINTING
        keys = list(column_keys) if column_keys is not None else None
        #: Compiled under a `schema_translate_map`: the SQL holds a placeholder per
        #: schema, which `bind()` fills in for each execution. Which map it was
        #: does not matter, only whether it names the default schema, as in Core.
        self._translates = bool(schema_map)
        # An executemany compiles differently, as in Core: an INSERT does not ask
        # for its generated key back, which sqlite's executemany would refuse.
        options = {"column_keys": keys, "linting": linting, "for_executemany": for_executemany}
        if schema_map:
            options["schema_translate_map"] = schema_map
        if cache_key is not None:
            options["cache_key"] = cache_key
        compiled = self._compiled = statement.compile(dialect=dialect, **options)
        # What `_variant()` compiles again with, and what this compile is for.
        self._column_keys, self._schema_map = column_keys, schema_map
        self._for_many = for_executemany
        #: Core compiles an INSERT/UPDATE per parameter key set and for one set or
        #: many; a read compiles the same whatever its parameters.
        self._writes = bool(
            getattr(statement, "is_insert", False) or getattr(statement, "is_update", False)
        )
        self._variants: dict[Any, CoreQuery[R]] | None = None
        # For an expanding statement this holds a POSTCOMPILE placeholder; `bind()`
        # returns the executable string.
        self.sql: str = compiled.string
        self._positional: bool = dialect.positional
        self._keys: tuple[str, ...] = tuple(compiled.positiontup or ())
        self._expanding: bool = bool(
            compiled.post_compile_params or compiled.literal_execute_params
        )
        self._prefetch = _prefetch_defaults(compiled)
        self._plan: Plan | None = plan(statement, compiled) if _returns_rows(statement) else None
        self._hydrate: Any = None
        self._codes: Any = None
        self._described: Any = None
        self._metadata: Any = None
        self._names: list[str] | None = None
        #: A result column the compiler has no name for (a bare `text()`), which
        #: `result_metadata` keys by the driver's name, as Core does; the engine
        #: learns it from the first run that reports it.
        self.needs_names: bool = self._plan is not None and any(
            column.keyname is None for column in compiled._result_columns
        )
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
            names = [c.keyname or str(c.name) for c in self._compiled._result_columns]
            metadata = SimpleResultMetaData(keys_for(self._plan, self._names or names))
            if not self.needs_names:
                self._metadata = metadata
        return metadata

    def name_columns(self, names: list[str]) -> None:
        """Record the driver's name for each result column; see `needs_names`."""
        self._names = names
        self.needs_names = False

    @property
    def entities(self) -> Plan | None:
        """What the rows hydrate into; None for a write without RETURNING."""
        return self._plan

    def bind(
        self,
        params: dict[str, Any] | None = None,
        extracted: Any = None,
        schema_map: Any = None,
    ) -> tuple[str, Any]:
        """Keyword arguments -> `(sql, parameters)` in the driver's own shape.

        `extracted` is the *calling* statement's cache key and is required for a
        query that came out of the cache: statements differing only in literals share
        one compiled object, so without it `values(id=51)` would silently run with the
        first statement's `50`. Values go through SQLAlchemy's bind processors, an
        expanding `IN` is rewritten into the SQL string, and the shape (tuple or dict)
        follows the dialect's paramstyle. Positional order always comes from
        `positiontup`, never from the caller. `schema_map` is this execution's
        `schema_translate_map`, for a query compiled under one: the cached query is
        shared by every map, so the schema is written in here, as Core's execution
        does (`_render_schema_translates`, SQLAlchemy-private).
        """
        compiled = self._compiled
        values = self._values(params, extracted)
        if self._expanding:
            state = compiled._process_parameters_for_postcompile(values)
            sql, bound = (
                state.statement,
                self._shape(
                    state.parameters,
                    {**compiled._bind_processors, **state.processors},
                    tuple(state.positiontup or ()),
                ),
            )
        else:
            sql, bound = self.sql, self._shape(values, compiled._bind_processors, self._keys)
        if self._translates:
            sql = compiled.preparer._render_schema_translates(sql, schema_map or {})
        return sql, bound

    def _variant(self, column_keys: tuple[str, ...] | None, many: bool) -> CoreQuery[R]:
        """This statement compiled as Core compiles it for parameters with these
        keys, run once or as an executemany. Built on first use and kept:
        `prepare()` cannot know the parameters or how its query will be run.
        """
        if column_keys == self._column_keys and many == self._for_many:
            return self
        variants = self._variants
        if variants is None:
            variants = self._variants = {}
        query = variants.get((column_keys, many))
        if query is None:
            query = variants[column_keys, many] = CoreQuery(
                self._compiled.statement, self.dialect, column_keys, self._schema_map, many
            )
        return query

    def _values(
        self, params: dict[str, Any] | None, extracted: Any, given: Any = None
    ) -> dict[str, Any]:
        """Every bind's value by name, before the bind processors: the caller's,
        the statement's own literals, and the Python-side defaults. `given` holds
        the keys whose values keep a default out, when not `params`' own."""
        literals, collected = None, self._collected
        if extracted is not None:
            literals, collected = extracted.bindparams, extracted.params
        if collected:
            params = {**collected, **(params or {})}
        values = self._compiled.construct_params(
            params or None, extracted_parameters=literals, escape_names=False
        )
        if self._prefetch:
            _fill_defaults(
                self._compiled, self._prefetch, values, (params or {}) if given is None else given
            )
        return values

    def bind_many(
        self, sets: Sequence[dict[str, Any]], extracted: Any = None, schema_map: Any = None
    ) -> tuple[str, list[Any], list[dict[str, Any]]]:
        """`bind()` for an executemany: one SQL string, each set in the driver's
        shape, and each set's values by name, which Core's insertmanyvalues sorts
        returned rows by.
        """
        if self._expanding:
            # A post-compile bind rewrites the SQL per set; psycopg would silently
            # write the wrong rows.
            raise StatementError(
                "an executemany cannot run a statement whose SQL is rewritten per "
                "parameter set by a post-compile bind — an expanding bind (an IN "
                "over a list) or a literal-execute bind: each set would need its "
                "own SQL, and executemany sends one statement for all of them. Run "
                "each set with its own execute(), under one transaction if they "
                "must stay atomic."
            )
        compiled = self._compiled
        # Core compiles for the first set's keys, and a column that set leaves
        # out gets its default in every set, a later set's value or not.
        first = sets[0] if sets else None
        values = [self._values(each, extracted, first) for each in sets]
        bound = [self._shape(each, compiled._bind_processors, self._keys) for each in values]
        sql = self.sql
        if self._translates:
            sql = compiled.preparer._render_schema_translates(sql, schema_map or {})
        return sql, bound, values

    def _shape(self, values: dict[str, Any], processors: Any, keys: tuple[str, ...]) -> Any:
        if self._positional:
            return tuple(
                processors[key](values[key]) if key in processors else values[key] for key in keys
            )
        escaped = self._compiled.escaped_bind_names
        return {
            escaped.get(key, key) if escaped else key: (
                processors[key](value) if key in processors else value
            )
            for key, value in values.items()
        }

    def hydrator(self, dialect: Any, description: Any, type_codes: Any) -> Any:
        """The generated `rows -> list` function for rows `description` describes.

        The result processors depend on the DBAPI type codes, so it is built from them
        and built again when the driver reports others: a migration changed a column's
        type under the statement. `type_codes` is the driver's (`Driver.type_codes`).
        The same description as last time is not compared again; asyncpg hands back
        the one cached with the prepared statement.
        """
        if description is self._described:
            return self._hydrate
        codes = type_codes(description)
        if codes != self._codes:
            assert self._plan is not None
            self._hydrate = compile_hydrator(self._plan, dialect, codes)
            self._codes = codes
        self._described = description
        return self._hydrate

    def __repr__(self) -> str:
        return f"<CoreQuery {self.sql!r} {self._plan!r}>"


def _prefetch_defaults(compiled: Any) -> tuple[Any, ...]:
    """The Python-side `default=`/`onupdate=` columns Core's execution context fills
    at execute time: `(column, bind key, (arg, is_scalar, is_callable, is_sentinel))`.
    The compiler lists them; the description tuples and key getter are private.
    """
    if compiled.insert_prefetch:
        columns, description = compiled.insert_prefetch, "_default_description_tuple"
    elif compiled.update_prefetch:
        columns, description = compiled.update_prefetch, "_onupdate_description_tuple"
    else:
        return ()
    key_of = compiled._within_exec_param_key_getter
    return tuple((column, key_of(column), getattr(column, description)) for column in columns)


class _DefaultContext:
    """What a context-sensitive default (`default=lambda ctx: ...`) may read."""

    __slots__ = ("compiled", "current_column", "current_parameters")

    def __init__(self, compiled: Any, parameters: dict[str, Any]):
        self.compiled = compiled
        self.current_parameters = parameters
        self.current_column: Any = None

    # Core's own, which reads only the three attributes above: in a multi-row
    # VALUES it hands each row's default that row's parameters.
    get_current_parameters = DefaultExecutionContext.get_current_parameters


def _fill_defaults(
    compiled: Any, prefetch: tuple[Any, ...], values: dict[str, Any], given: dict[str, Any]
) -> None:
    """Fill each defaulted column the caller left out, as Core's execution context
    does. Compiled once without the caller's keys, an `insert(table)` lists every
    defaulted column, so a supplied value must win.
    """
    context = _DefaultContext(compiled, values)
    for column, key, (arg, is_scalar, is_callable, _sentinel) in prefetch:
        if key in given:
            continue
        if is_scalar:
            values[key] = arg
        elif is_callable:
            context.current_column = column
            values[key] = arg(context)
        else:
            raise UnsupportedError(
                f"{column} has a default rowform cannot fill client-side ({arg!r}); "
                f"give the column a value, or use a server_default"
            )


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
    statement = _statement(statement)
    if not _returns_rows(statement):
        raise StatementError(
            "this statement produces no rows; hydrating it would return [] and "
            "look like 'nothing matched'. Use execute() for it, or add "
            "returning(...)."
        )
    return statement
