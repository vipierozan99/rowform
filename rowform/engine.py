"""`rf.Engine`: rowform's read/write layer over a SQLAlchemy `AsyncEngine`.

SQLAlchemy owns the pool, the transactions and the schema; rowform compiles
statements once (`query.py`) and runs them on the driver connection beneath
SQLAlchemy's, which is what lets a read run inside a caller's own session
transaction (`connect(bind=...)`). rowform never opens or disposes the engine.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import warnings
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import AbstractContextManager, aclosing, asynccontextmanager, nullcontext
from time import perf_counter
from typing import Any, TypeVar, overload

import sqlalchemy as sa
from sqlalchemy import Select
from sqlalchemy.engine.interfaces import CacheStats
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.util import greenlet_spawn

from .connection import _ACTIVE, Connection
from .drivers import Driver, driver_for
from .errors import (
    ConfigurationError,
    EngineStateError,
    StatementError,
    UncacheableStatementWarning,
)
from .planner import models_selected
from .query import CoreQuery, _one_row
from .verify import verify

_LOG = logging.getLogger("rowform")


#: Called after every statement with the SQL, the round-trip seconds, the row
#: count (`None` for a statement that returns none), and what the statement cache
#: did, in SQLAlchemy's `CacheStats` (`None` where nothing was looked up: a hoisted
#: `CoreQuery`, a raw string, a COPY).
Observer = Callable[[str, float, "int | None", "CacheStats | None"], None]

#: Called with the SQL of every driver round trip; the context manager it returns is
#: entered before the statement goes out and exited when the driver answers or
#: raises (a stream: once per chunk). For a tracing span; never held across a yield.
Around = Callable[[str], AbstractContextManager[Any]]

_NO_AROUND = nullcontext()


#: Compiled statements kept (LRU). SQLAlchemy's `compiled_cache` default, for the
#: same reason: statements built per request would otherwise accumulate forever.
DEFAULT_CACHE_SIZE = 500

# One type variable per selected entity: `Select` is parameterised by a tuple.
R = TypeVar("R")
R2 = TypeVar("R2")
R3 = TypeVar("R3")
R4 = TypeVar("R4")


class Engine:
    """rowform's row layer over a SQLAlchemy `AsyncEngine`."""

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        observer: Observer | None = None,
        around: Around | None = None,
        cache_size: int | None = DEFAULT_CACHE_SIZE,
        verify_cache: bool = False,
    ):
        if cache_size is not None and cache_size < 1:
            raise ConfigurationError(
                f"cache_size must be at least 1, or None for no limit; got {cache_size}"
            )
        if not isinstance(engine, AsyncEngine):
            raise ConfigurationError(
                f"rf.Engine wraps a SQLAlchemy AsyncEngine, got {type(engine).__name__}. "
                f"Build one with create_async_engine(url) and hand it here; rowform "
                f"does not open connections of its own."
            )
        #: The wrapped engine; never opened or disposed here.
        self.sa_engine = engine
        self.driver: Driver = driver_for(engine.dialect)
        self.driver.configure(engine)
        #: Reassignable at any time; `None` disables it. Exceptions it raises are
        #: not caught — it runs on the caller's path.
        self.observer = observer
        #: Reassignable like `observer`; see `Around`.
        self.around = around
        self._cache_size = cache_size
        #: For a test suite: every cache hit is compared with a fresh compile of
        #: the statement that hit (`verify.py`).
        self._verify = verify_cache
        self._queries: OrderedDict[Any, CoreQuery[Any]] = OrderedDict()

    @property
    def dialect(self) -> Any:
        """The engine's own dialect — one SQLAlchemy has run `initialize()` against, so
        it knows the server version where a freshly constructed dialect does not.
        """
        return self.sa_engine.dialect

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.sa_engine.url!r}>"

    # --- statements ---------------------------------------------------------

    @overload
    def prepare(self, statement: Select[R]) -> CoreQuery[R]: ...

    @overload
    def prepare(self, statement: Select[R, R2]) -> CoreQuery[tuple[R, R2]]: ...

    @overload
    def prepare(self, statement: Select[R, R2, R3]) -> CoreQuery[tuple[R, R2, R3]]: ...

    @overload
    def prepare(
        self, statement: Select[R, R2, R3, R4]
    ) -> CoreQuery[tuple[R, R2, R3, R4]]: ...

    @overload
    def prepare(self, statement: Any) -> CoreQuery[Any]: ...

    def prepare(self, statement: Any) -> Any:
        """Compile a statement for this engine's dialect, once. An INSERT/UPDATE
        compiles again per parameter key set and for an executemany, as Core does.

        `fetch_all` does this for you and caches the result under SQLAlchemy's
        structural cache key; hoisting a `CoreQuery` only saves that lookup.
        """
        return CoreQuery(statement, self.dialect, None, self._schema_map(statement, None))

    def _option(self, name: str, statement: Any, options: Any) -> Any:
        """The execution option in force for `statement`, from the options of the
        connection running it (`options`; the engine's when None) and then the
        statement's own, in Core's order of precedence.
        """
        if options is None:
            options = self.sa_engine.sync_engine.get_execution_options()
        if name in options:
            return options[name]
        if isinstance(statement, CoreQuery):
            # A prepared query runs under the options of the statement it was
            # compiled from, as that statement would.
            statement = statement._compiled.statement
        return statement.get_execution_options().get(name)

    def _schema_map(self, statement: Any, options: Any) -> Any:
        return self._option("schema_translate_map", statement, options)

    async def _meet_the_server(self) -> None:
        """SQLAlchemy learns the server on a dialect's first connection, and the
        compiler reads what it learned: the version, the default schema. A one-shot
        compiles before it checks a connection out, so the first on a new engine
        opens one for that; the pool keeps it for the statement itself.
        """
        async with self.sa_engine.connect():
            pass

    def _query_for(
        self, statement: Any, params: Any = None, options: Any = None
    ) -> tuple[CoreQuery[Any], Any, CacheStats | None, Any]:
        """The compiled query, this statement's own cache key, and what the cache did.

        The structural cache key ignores literals, so the cached compiled object holds
        the *first* statement's; the caller's travel separately on its `CacheKey`
        (private, like `_generate_cache_key`). `.key` because `CacheKey` is unhashable.
        Bounded LRU so statements built per request do not accumulate forever.

        An INSERT/UPDATE compiles once per set of parameter keys (an executemany's
        first set), as Core does: a column the parameters leave out then gets its
        `default=`/`onupdate=`, or the server's, rather than NULL. An executemany is
        compiled as one and kept apart from a single execute, also as Core does. The models the
        statement selects are part of the key because they decide the row shape and
        `alias(of=...)` keeps them out of SQLAlchemy's. A prepared write gets the
        same from the compiles it keeps itself (`CoreQuery._variant`).
        """
        if isinstance(statement, CoreQuery):
            # Another driver's paramstyle would fail as a cryptic driver error.
            if statement.dialect.driver != self.dialect.driver:
                raise ConfigurationError(
                    f"this CoreQuery was compiled for {statement.dialect.name}+"
                    f"{statement.dialect.driver} and this engine is {self.dialect.name}+"
                    f"{self.dialect.driver}; the compiled SQL would use the wrong "
                    f"paramstyle. prepare() the statement on this engine."
                )
            schema_map = self._schema_map(statement, options)
            if schema_map and not statement._translates:
                raise ConfigurationError(
                    "this CoreQuery was prepared without a schema_translate_map and "
                    "is running under one; its SQL already names the schema, so the "
                    "map cannot apply. prepare() it on an engine whose execution "
                    "options carry the map, or pass the statement itself."
                )
            if statement._writes:
                statement = statement._variant(
                    _column_keys(statement._compiled.statement, params),
                    isinstance(params, (list, tuple)),
                )
            return statement, None, None, schema_map
        schema_map = self._schema_map(statement, options)
        column_keys = _column_keys(statement, params)
        many = isinstance(params, (list, tuple))
        cache_key = statement._generate_cache_key()
        if cache_key is None:
            # Uncacheable construct (e.g. `postgresql.insert()`, `inherit_cache=False`):
            # compile fresh; the compiled object then holds this statement's literals.
            query = CoreQuery(statement, self.dialect, column_keys, schema_map, many)
            warnings.warn(
                f"SQLAlchemy gave this statement no cache key, so it is compiled on "
                f"every call: {query.sql}",
                UncacheableStatementWarning,
                stacklevel=_frames_to_caller(),
            )
            return query, None, CacheStats.NO_CACHE_KEY, schema_map
        queries = self._queries
        key = (cache_key.key, column_keys, models_selected(statement), bool(schema_map), many)
        query = queries.get(key)
        status = CacheStats.CACHE_HIT
        if query is None:
            status = CacheStats.CACHE_MISS
            query = queries[key] = CoreQuery(statement, self.dialect, column_keys, schema_map, many)
            if self._cache_size is not None and len(queries) > self._cache_size:
                queries.popitem(last=False)
        else:
            queries.move_to_end(key)
            if self._verify:
                fresh = CoreQuery(statement, self.dialect, column_keys, schema_map, many)
                verify(query, fresh, cache_key)
        return query, cache_key, status, schema_map

    @property
    def cached_statements(self) -> int:
        """How many compiled statements are held."""
        return len(self._queries)

    # --- reads --------------------------------------------------------------

    @overload
    async def fetch_all(self, statement: CoreQuery[R], **params: Any) -> list[R]: ...

    @overload
    async def fetch_all(self, statement: Select[R], **params: Any) -> list[R]: ...

    @overload
    async def fetch_all(
        self, statement: Select[R, R2], **params: Any
    ) -> list[tuple[R, R2]]: ...

    @overload
    async def fetch_all(
        self, statement: Select[R, R2, R3], **params: Any
    ) -> list[tuple[R, R2, R3]]: ...

    @overload
    async def fetch_all(
        self, statement: Select[R, R2, R3, R4], **params: Any
    ) -> list[tuple[R, R2, R3, R4]]: ...

    @overload
    async def fetch_all(self, statement: Any, **params: Any) -> list[Any]: ...

    async def fetch_all(self, statement: Any, **params: Any) -> Any:
        """Hydrated rows. `**params` supplies the statement's `bindparam()` values.

        The statement decides the row: one selected entity yields that entity
        (`select(User)` -> `User`, `select(User.name)` -> `str`); two or more yield a
        tuple. The overloads say the same by arity, which is the most a checker can
        tell; past four entities the row is `Any`.

        A one-shot: a SELECT runs outside any transaction, straight from the pool
        (`_direct_connection`), so no isolation level applies to it — a read that
        needs one belongs in `begin()`. On asyncpg the run that first prepares the
        statement on a connection is inside one (`AsyncpgDriver.fetch`). A read
        refused because the schema changed under its statement runs once more
        (`_fetch`). A write with RETURNING commits, or the pool's rollback on release
        would discard it.
        """
        self._reject_if_in_transaction("fetch_all")
        if self.dialect.default_schema_name is None:
            await self._meet_the_server()
        query, extracted, status, schema_map = self._require_rows(statement, params)
        rows, hydrate = await self._run(
            query, params, self._acquire_for(query), extracted, status, schema_map
        )
        return hydrate(rows)

    @overload
    def fetch_iter(
        self, statement: CoreQuery[R], *, chunk: int = ..., **params: Any
    ) -> AsyncIterator[R]: ...

    @overload
    def fetch_iter(
        self, statement: Select[R], *, chunk: int = ..., **params: Any
    ) -> AsyncIterator[R]: ...

    @overload
    def fetch_iter(
        self, statement: Select[R, R2], *, chunk: int = ..., **params: Any
    ) -> AsyncIterator[tuple[R, R2]]: ...

    @overload
    def fetch_iter(
        self, statement: Select[R, R2, R3], *, chunk: int = ..., **params: Any
    ) -> AsyncIterator[tuple[R, R2, R3]]: ...

    @overload
    def fetch_iter(
        self, statement: Select[R, R2, R3, R4], *, chunk: int = ..., **params: Any
    ) -> AsyncIterator[tuple[R, R2, R3, R4]]: ...

    @overload
    def fetch_iter(
        self, statement: Any, *, chunk: int = ..., **params: Any
    ) -> AsyncIterator[Any]: ...

    def fetch_iter(self, statement: Any, *, chunk: int = 1000, **params: Any) -> Any:
        """The same rows as `fetch_all`, `chunk` at a time, through a server-side cursor.

        The connection is held for the whole iteration; leaving the `async for` early
        closes the cursor. psycopg cannot stream `INSERT ... RETURNING` (postgres will
        not DECLARE a cursor for it) and raises `UnsupportedError`; asyncpg and sqlite can.
        """
        self._reject_if_in_transaction("fetch_iter")
        return self._iterate(statement, chunk, params, None)

    async def _iterate(
        self, statement: Any, chunk: int, params: dict[str, Any], acquire: Any
    ) -> AsyncGenerator[Any, None]:
        """Shared by `Engine.fetch_iter` and `Connection.fetch_iter`; `acquire=None`
        means take a pooled connection, resolved after compiling (a RETURNING write
        needs the committing checkout).
        """
        if chunk < 1:
            raise ConfigurationError(f"chunk must be at least 1, got {chunk}")
        if self.dialect.default_schema_name is None:
            await self._meet_the_server()
        query, extracted, status, schema_map = self._require_rows(statement, params)
        if acquire is None:
            acquire = self._acquire_for(query, stream=True)
        sql, bound = query.bind(params, extracted, schema_map)
        observer = self.observer
        start = perf_counter() if observer is not None else 0.0
        total = 0
        try:
            async with acquire() as conn, aclosing(
                self._stream(conn, sql, bound, chunk, query)
            ) as chunks:
                async for rows, description in chunks:
                    hydrate = query.hydrator(self.dialect, description, self.driver.type_codes)
                    total += len(rows)
                    for row in hydrate(rows):
                        yield row
        finally:
            # One call per stream, rows actually delivered, consumer time included;
            # in `finally` so an abandoned iteration is still reported.
            self._observe(observer, sql, start, total, status)

    @overload
    async def fetch_one(self, statement: CoreQuery[R], **params: Any) -> R | None: ...

    @overload
    async def fetch_one(self, statement: Select[R], **params: Any) -> R | None: ...

    @overload
    async def fetch_one(
        self, statement: Select[R, R2], **params: Any
    ) -> tuple[R, R2] | None: ...

    @overload
    async def fetch_one(
        self, statement: Select[R, R2, R3], **params: Any
    ) -> tuple[R, R2, R3] | None: ...

    @overload
    async def fetch_one(
        self, statement: Select[R, R2, R3, R4], **params: Any
    ) -> tuple[R, R2, R3, R4] | None: ...

    @overload
    async def fetch_one(self, statement: Any, **params: Any) -> Any: ...

    async def fetch_one(self, statement: Any, **params: Any) -> Any:
        """The first row, or None, shaped as `fetch_all` shapes it.

        Narrowed to `LIMIT 1` where that is safe (`_one_row`). For one column of the
        row, narrow the statement with `with_only_columns` instead.
        """
        self._reject_if_in_transaction("fetch_one")
        if self.dialect.default_schema_name is None:
            await self._meet_the_server()
        query, extracted, status, schema_map = self._require_rows(
            _one_row(statement), params
        )
        rows, hydrate = await self._run(
            query, params, self._acquire_for(query), extracted, status, schema_map
        )
        hydrated = hydrate(rows)
        return hydrated[0] if hydrated else None

    # --- writes -------------------------------------------------------------

    async def execute(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """Run a statement in a scope of its own and return a SQLAlchemy `Result`.

        Anything but a SELECT is committed, because the pool's rollback on release
        would otherwise discard it. Keyed on `is_select`, not "returns rows": a write
        with RETURNING returns rows and is still a write. An executemany commits too.
        """
        self._reject_if_in_transaction("execute")
        return await self._execute_scoped(statement, parameters, params)

    async def _execute_scoped(self, statement: Any, parameters: Any, params: dict[str, Any]) -> Any:
        """`execute()` past the in-transaction guard, so `scalar()`/`scalars()` share it."""
        if self.dialect.default_schema_name is None:
            await self._meet_the_server()
        many = isinstance(parameters, (list, tuple))
        if many and len(parameters) == 1 and not params:
            parameters, many = parameters[0], False  # as `_execute_any` reads it
        resolved = self._query_for(statement, parameters or params)
        async with self._scope(commit=many or not resolved[0].is_select) as conn:
            return await conn._execute_any(statement, parameters, params, resolved)

    async def scalar(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """`execute(...).scalar()`, in a scope of its own."""
        self._reject_if_in_transaction("scalar")
        return (await self._execute_scoped(statement, parameters, params)).scalar()

    async def scalars(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """`execute(...).scalars()`, in a scope of its own; rows are already buffered."""
        self._reject_if_in_transaction("scalars")
        return (await self._execute_scoped(statement, parameters, params)).scalars()

    async def execute_many(self, statement: Any, params: Sequence[dict[str, Any]]) -> Any:
        """One compiled statement, many parameter sets, one driver round trip.
        Returns the driver's report; `execute(stmt, [...])` wraps the same in a `Result`.
        """
        self._reject_if_in_transaction("execute_many")
        async with self._scope(commit=True) as conn:
            return await conn.execute_many(statement, params)

    async def copy_in(
        self,
        table: sa.Table,
        rows: Sequence[dict[str, Any]],
        *,
        columns: Sequence[str] | None = None,
    ) -> int:
        """Bulk-load rows through the server's COPY path. Returns how many.

        A load path, not a write path: no RETURNING, no ON CONFLICT. `columns` defaults
        to every column of the table. Values go through the same bind processors a
        parameterised INSERT uses, since COPY bypasses the statement path where those
        run. Refused inside a scope, as the one-shot reads are.
        """
        self._reject_if_in_transaction("copy_in")
        async with self._checkout(commit=True) as (_, dbapi_conn):
            return await self._copy_in(self.driver.native(dbapi_conn), table, rows, columns)

    async def _copy_in(
        self,
        conn: Any,
        table: sa.Table,
        rows: Sequence[dict[str, Any]],
        columns: Sequence[str] | None,
        options: Any = None,
    ) -> int:
        if not rows:
            return 0
        # COPY is not compiled, so the schema is translated here: `options` are the
        # connection's, or the engine's for a one-shot, as for a statement.
        if options is None:
            options = self.sa_engine.sync_engine.get_execution_options()
        schema_map = options.get("schema_translate_map") or {}
        schema = schema_map.get(table.schema, table.schema)
        names = list(columns) if columns is not None else [c.key for c in table.columns]
        selected = [table.columns[name] for name in names]
        processors = [
            column.type._cached_bind_processor(self.dialect) for column in selected
        ]
        records = [
            tuple(
                processor(row[column.key]) if processor is not None else row[column.key]
                for column, processor in zip(selected, processors, strict=True)
            )
            for row in rows
        ]
        observer = self.observer
        start = perf_counter() if observer is not None else 0.0
        label = f"COPY {table.name} ({', '.join(names)})"
        with self._around(label):
            try:
                copied = await self.driver.copy_in(
                    conn, table, schema, [c.name for c in selected], records
                )
            except self.driver.errors as err:
                raise self._wrap(err, conn, label, None)
        self._observe(observer, label, start, copied)
        return copied

    # --- schema -------------------------------------------------------------

    async def create_all(self, metadata: sa.MetaData) -> None:
        """Create every table in `metadata`, through SQLAlchemy's own `SchemaGenerator`.
        `checkfirst=False`: this is bootstrap; point Alembic at the same `metadata` otherwise.
        """
        async with self.sa_engine.begin() as conn:
            await conn.run_sync(metadata.create_all, checkfirst=False)

    async def drop_all(self, metadata: sa.MetaData, *, ignore_missing: bool = True) -> None:
        """Drop every table in `metadata`; `ignore_missing` is SQLAlchemy's `checkfirst`."""
        async with self.sa_engine.begin() as conn:
            await conn.run_sync(metadata.drop_all, checkfirst=ignore_missing)

    # --- connections and transactions ---------------------------------------

    @asynccontextmanager
    async def _checkout(self, *, commit: bool = False) -> AsyncIterator[tuple[Any, Any]]:
        """One pooled checkout, as `(sqlalchemy_connection, dbapi_connection)`: the
        second is SQLAlchemy's adapter, which `driver.native()` turns into what the
        driver runs on.

        `commit=True` is load-bearing: a one-shot write run on the driver connection
        sits in the driver's own implicit transaction (pysqlite, psycopg) and the pool's
        rollback on release silently discards it. Also handles cancellation and
        disconnect (`_is_disconnect`).
        """
        cm = self.sa_engine.begin() if commit else self.sa_engine.connect()
        async with cm as conn:
            fairy = await conn.get_raw_connection()
            dbapi_conn = fairy.dbapi_connection
            try:
                yield conn, dbapi_conn
            except asyncio.CancelledError:
                # The statement may still be running (aiosqlite's worker thread) and
                # the pool will hand this connection to the next borrower regardless.
                await self.driver.on_cancelled(self.driver.native(dbapi_conn))
                raise
            except Exception as err:
                if self._is_disconnect(err, fairy.dbapi_connection):
                    await conn.invalidate()
                raise

    def _is_disconnect(self, err: Exception, dbapi_connection: Any) -> bool:
        """Ask the dialect whether `err` means the connection is dead.

        rowform runs statements on the driver connection, so SQLAlchemy never sees the
        exception and never runs this itself; without it a dead connection goes back
        into the pool. A wrapped error is asked about by its `orig`, and marked
        `connection_invalidated` as SQLAlchemy marks it.
        """
        orig = getattr(err, "orig", err)
        dead = bool(self.dialect.is_disconnect(orig, dbapi_connection, None))
        if dead and isinstance(err, DBAPIError):
            err.connection_invalidated = True
        return dead

    def _wrap(
        self, err: Exception, conn: Any, sql: str | None, params: Any, *, multi: bool = False
    ) -> Exception:
        """`err`, a driver error, as the `sa.exc.DBAPIError` subclass SQLAlchemy's
        `Connection` would have raised, so `except sa.exc.IntegrityError` keeps working.
        Its `orig` is the DBAPI exception and its cause the same, as in SQLAlchemy.

        A statement the schema changed under also invalidates what was prepared
        before (`Driver.invalidate`), as Core's execution context does for its own.
        """
        if self.driver.is_stale(err):
            self.driver.invalidate(conn)
        dbapi = self.dialect.loaded_dbapi
        translated = self.driver.translate(err)
        wrapped = DBAPIError.instance(
            sql,
            params,
            translated,
            dbapi.Error,
            hide_parameters=self.sa_engine.sync_engine.hide_parameters,
            dialect=self.dialect,
            ismulti=multi,
        )
        wrapped.__cause__ = translated
        return wrapped

    @asynccontextmanager
    async def _direct_connection(self) -> AsyncIterator[Any]:
        """A pooled driver connection with no `Connection` around it, for one-shot reads.

        `Pool.connect()` directly keeps the pool (pre-ping, recycle, pool events, the
        sqlite `connect` listener) and skips `Connection`/`AsyncConnection` and two
        greenlet crossings. What it skips is exactly the `engine_connect` event, so an
        engine with any listener there (`execution_options(isolation_level=...)`,
        a caller's own) takes the ordinary checkout instead (`_acquire_for`). The
        driver puts the connection in autocommit for the block (`Driver.autocommit`).
        """
        pool = self.sa_engine.sync_engine.pool
        fairy = await greenlet_spawn(pool.connect)
        dbapi_conn = fairy.dbapi_connection
        assert dbapi_conn is not None  # a fresh checkout is never invalidated
        driver_conn = self.driver.native(dbapi_conn)
        try:
            async with self.driver.autocommit(driver_conn):
                yield driver_conn
        except asyncio.CancelledError:
            await self.driver.on_cancelled(driver_conn)
            raise
        except Exception as err:
            if self._is_disconnect(err, dbapi_conn):
                # The adapter's close needs a greenlet to await in.
                await greenlet_spawn(fairy.invalidate)
            raise
        finally:
            await greenlet_spawn(fairy.close)

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        """The read seam: a checked-out connection as the driver runs on it, nothing
        committed. A mock engine overrides this and `_direct_connection`.
        """
        async with self._checkout() as (_, dbapi_conn):
            yield self.driver.native(dbapi_conn)

    @asynccontextmanager
    async def _write_connection(self) -> AsyncIterator[Any]:
        """`_connection()`, committed on the way out."""
        async with self._checkout(commit=True) as (_, dbapi_conn):
            yield self.driver.native(dbapi_conn)

    def _acquire_for(self, query: CoreQuery[Any], *, stream: bool = False) -> Any:
        """Which checkout a one-shot takes: committing for a write, direct for a SELECT
        unless something listens on `engine_connect`, ordinary for a stream (psycopg's
        server-side cursor needs a transaction).
        """
        if not query.is_select:
            return self._write_connection
        if stream or len(self.sa_engine.sync_engine.dispatch.engine_connect):
            return self._connection
        return self._direct_connection

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[Any]:
        """Raw driver connection, for anything this engine does not model."""
        async with self._checkout() as (_, dbapi_conn):
            yield dbapi_conn.driver_connection

    @asynccontextmanager
    async def _scope(self, *, commit: bool) -> AsyncIterator[Connection]:
        """One checkout as a `Connection` that does not autobegin, for the engine's own
        `execute`-track one-shots.
        """
        async with self._checkout(commit=commit) as (sa_conn, dbapi_conn):
            yield Connection(self, sa_conn, dbapi_conn, owns=False)

    @asynccontextmanager
    async def connect(self, bind: Any = None, **execution_options: Any) -> AsyncIterator[Connection]:
        """A connection scope — `AsyncEngine.connect()`: commit-as-you-go, the first
        statement autobegins, leaving without `commit()` rolls back.

        `bind=` runs on an `AsyncConnection` or `AsyncSession` somebody else owns:
        statements see that transaction's uncommitted writes and roll back with it,
        and rowform neither begins nor ends anything. Flush the session first: rowform
        reads the connection under it, so a pending `add()` is not yet in the database
        and nothing here autoflushes it. `execution_options` reach
        `AsyncConnection.execution_options()`.
        """
        if bind is not None:
            if execution_options:
                raise ConfigurationError(
                    "execution_options cannot be set on a connection rowform did not "
                    "open; configure them where the connection was opened"
                )
            sa_conn = await self._resolve(bind)
            conn = Connection(self, sa_conn, await self._dbapi_connection(sa_conn), owns=False)
            # Registered even though bound, so `engine.fetch_*` inside is refused.
            conn._enter()
            try:
                yield conn
            finally:
                conn._exit()
            return
        async with self._checkout() as (sa_conn, dbapi_conn):
            if execution_options:
                await sa_conn.execution_options(**execution_options)
            conn = Connection(self, sa_conn, dbapi_conn)
            conn._enter()
            try:
                yield conn
            finally:
                conn._exit()

    @asynccontextmanager
    async def begin(self, **execution_options: Any) -> AsyncIterator[Connection]:
        """A connection scope with a transaction open — `AsyncEngine.begin()`: commits on
        clean exit, rolls back on exception, `conn.begin_nested()` for savepoints.
        """
        async with self._checkout() as (sa_conn, dbapi_conn):
            if execution_options:
                await sa_conn.execution_options(**execution_options)
            async with sa_conn.begin():
                conn = Connection(self, sa_conn, dbapi_conn)
                conn._enter()
                try:
                    yield conn
                except asyncio.CancelledError:
                    # Here, not only in `_checkout`: the rollback on the way out would
                    # wait behind a statement still running in aiosqlite's thread.
                    await self.driver.on_cancelled(self.driver.native(dbapi_conn))
                    raise
                finally:
                    conn._exit()

    async def _resolve(self, target: Any) -> AsyncConnection:
        """The `AsyncConnection` behind an `AsyncConnection` or an `AsyncSession`.

        A session binding tables or classes to several engines has no one connection:
        it is asked for the one to this engine, in its transaction.
        """
        if isinstance(target, AsyncConnection):
            conn = target
        else:
            connection = getattr(target, "connection", None)
            if connection is None:
                raise ConfigurationError(
                    f"bind= takes an AsyncConnection or an AsyncSession, got "
                    f"{type(target).__name__}"
                )
            binds = getattr(target, "binds", None)
            if binds:
                conn = await connection(bind_arguments={"bind": self._bind_in(target, binds)})
            else:
                conn = await connection()
        driver = conn.engine.dialect.driver
        if driver != self.dialect.driver:
            raise ConfigurationError(
                f"this engine compiles for {self.dialect.driver} and that connection "
                f"is {driver}; the compiled SQL would use the wrong paramstyle. Use "
                f"an rf.Engine wrapping that connection's own engine."
            )
        return conn

    def _bind_in(self, session: Any, binds: dict[Any, Any]) -> Any:
        """The session's own bind for this engine: an engine, or a connection it was
        given, as SQLAlchemy's sync session takes it."""
        mine = self.sa_engine.sync_engine
        for bind in [getattr(session.sync_session, "bind", None), *binds.values()]:
            if bind is None:
                continue
            sync = bind.sync_connection if isinstance(bind, AsyncConnection) else bind
            sync = getattr(sync, "sync_engine", sync)
            if getattr(sync, "engine", sync) is mine:
                return sync
        raise ConfigurationError(
            f"that session is not bound to this rf.Engine's engine ({self.sa_engine.url!r}); "
            f"wrap the engine the session binds these tables to"
        )

    @staticmethod
    async def _dbapi_connection(conn: AsyncConnection) -> Any:
        return (await conn.get_raw_connection()).dbapi_connection

    def _reject_if_in_transaction(self, method: str) -> None:
        """Inside `connect()`/`begin()` a one-shot would take a *different* pooled
        connection and miss the scope's uncommitted state; fail loudly instead.
        """
        # Walk the whole stack: another engine's scope may be innermost.
        active = _ACTIVE.get()
        while active is not None and active._engine is not self:
            active = active._outer
        if active is not None:
            raise EngineStateError(
                f"engine.{method}() was called inside connect()/begin(); it would run "
                f"on a different pooled connection and miss the scope's uncommitted "
                f"state. Use conn.{method}() instead."
            )

    # --- shared plumbing ----------------------------------------------------

    def _require_rows(
        self, statement: Any, params: Any = None, options: Any = None
    ) -> tuple[CoreQuery[Any], Any, CacheStats | None, Any]:
        query, extracted, status, schema_map = self._query_for(statement, params, options)
        if not query.returns_rows:
            raise StatementError(
                "this statement produces no rows; hydrating it would return [] and "
                "look like 'nothing matched'. Use execute() for it, or add "
                "returning(...)."
            )
        return query, extracted, status, schema_map

    async def _run(
        self,
        query: CoreQuery[Any],
        params: dict[str, Any],
        acquire: Any,
        extracted: Any = None,
        status: CacheStats | None = None,
        schema_map: Any = None,
    ) -> Any:
        """Execute and return `(rows, hydrator)`. The hydrator is checked against the
        driver's description whenever there is one: postgres `Numeric` needs the DBAPI
        type codes, and a migration can change them.
        """
        sql, bound = query.bind(params, extracted, schema_map)
        observer = self.observer
        async with acquire() as conn:
            # Timed from here: the observer's contract is the driver round trip.
            start = perf_counter() if observer is not None else 0.0
            rows, description = await self._fetch(
                conn, sql, bound, query._hydrate is None or query.needs_names
            )
        self._name_columns(query, description)
        hydrate = (
            query._hydrate
            if description is None
            else query.hydrator(self.dialect, description, self.driver.type_codes)
        )
        self._observe(observer, sql, start, len(rows), status)
        return rows, hydrate

    async def _run_many(
        self,
        query: CoreQuery[Any],
        sets: Sequence[dict[str, Any]],
        acquire: Any,
        extracted: Any,
        status: CacheStats | None,
        schema_map: Any,
        page_size: int | None,
    ) -> Any:
        """`_run` for many parameter sets, by Core's "insertmanyvalues": the INSERT
        is rewritten into multi-row statements, a page of sets each, and their
        RETURNING rows collected. The rewriting and the sorting of rows into
        parameter order are SQLAlchemy's own (`_deliver_insertmanyvalues_batches`,
        private), so the SQL and the rows are Core's.
        """
        compiled = query._compiled
        imv = compiled._insertmanyvalues
        if imv is None:
            raise StatementError(
                f"{self.dialect.name}+{self.dialect.driver} cannot return rows from "
                f"an executemany of this statement, as in Core: RETURNING over many "
                f"parameter sets is for a plain INSERT only. Run each one with its "
                f"own execute(), or leave the RETURNING out: {query.sql}"
            )
        sql, bound, values = query.bind_many(sets, extracted, schema_map)
        context = _ManyContext(compiled, values, schema_map, page_size)
        batches = self.dialect._deliver_insertmanyvalues_batches(
            None, context, sql, bound, None, context
        )
        observer = self.observer
        codes: list[Any] = []
        async with acquire() as conn:
            # Resuming the generator is what sorts the batch just fetched.
            for batch in batches:
                start = perf_counter() if observer is not None else 0.0
                context.fetched, description = await self._fetch(
                    conn, batch.replaced_statement, batch.replaced_parameters, True
                )
                codes = self.driver.type_codes(description)
                self._name_columns(query, description)
                context.description = [(None, code) for code in codes]
                self._observe(
                    observer, batch.replaced_statement, start, len(context.fetched), status
                )
        rows = context._insertmanyvalues_rows
        # Columns SQLAlchemy added to RETURNING to sort by; the caller asked for none.
        extra = imv.num_sentinel_columns if imv.sentinel_columns is not None else 0
        if extra:
            rows, codes = [row[:-extra] for row in rows], codes[:-extra]
        return rows, query.hydrator(self.dialect, codes, list)

    async def _fetch(self, conn: Any, sql: str, bound: Any, describe: bool) -> Any:
        """`driver.fetch`, inside `around`. A statement the schema changed under, with
        no transaction open, is prepared again and run once more, as asyncpg does for
        its own cache: nothing was done, so nothing is lost. `around` sees both round
        trips, and the first one fail. Inside a transaction it raises, which aborted it,
        as Core does.
        """
        driver = self.driver
        retry = False
        try:
            with self._around(sql):
                try:
                    return await driver.fetch(conn, sql, bound, describe)
                except driver.errors as err:
                    retry = driver.is_stale(err) and not driver.in_transaction(conn)
                    raise self._wrap(err, conn, sql, bound)
        except DBAPIError:
            if not retry:
                raise
        with self._around(sql):
            try:
                return await driver.fetch(conn, sql, bound, True)
            except driver.errors as err:
                raise self._wrap(err, conn, sql, bound)

    def _chunks(self, query: CoreQuery[Any], params: dict[str, Any], extracted: Any,
                default_chunk: int, acquire: Any, status: CacheStats | None = None,
                schema_map: Any = None) -> Any:
        """A factory of async chunk iterators for `Connection.stream()`, sized by what
        SQLAlchemy asks for (`partitions(50)`) or the caller's `chunk=`.
        """

        async def chunks(size: int | None) -> AsyncIterator[list[Any]]:
            # Not `size or default`: an explicit 0 must reach the guard below.
            wanted = size if size is not None else default_chunk
            if wanted < 1:
                raise ConfigurationError(f"chunk must be at least 1, got {wanted}")
            sql, bound = query.bind(params, extracted, schema_map)
            observer = self.observer
            start = perf_counter() if observer is not None else 0.0
            total = 0
            async with acquire() as conn, aclosing(
                self._stream(conn, sql, bound, wanted, query)
            ) as batches:
                async for rows, description in batches:
                    hydrate = query.hydrator(self.dialect, description, self.driver.type_codes)
                    self._name_columns(query, description)
                    total += len(rows)
                    yield hydrate(rows)
            self._observe(observer, sql, start, total, status)

        return chunks

    def _name_columns(self, query: CoreQuery[Any], description: Any) -> None:
        if query.needs_names and description is not None:
            query.name_columns(self.driver.column_names(description))

    def _around(self, sql: str) -> AbstractContextManager[Any]:
        around = self.around
        return _NO_AROUND if around is None else around(sql)

    async def _stream(
        self, conn: Any, sql: str, bound: Any, chunk: int, query: CoreQuery[Any]
    ) -> AsyncGenerator[tuple[Any, Any], None]:
        """The driver's chunks, each fetch inside `around`: entering it once for the
        whole stream would hold it across the consumer's code at every yield.
        Closed explicitly (`async for` would leave it to GC) so the cursor goes
        before the connection is released.
        """
        async with aclosing(self.driver.stream(conn, sql, bound, chunk, query)) as chunks:
            while True:
                with self._around(sql):
                    try:
                        batch = await anext(chunks)
                    except StopAsyncIteration:
                        return
                    except self.driver.errors as err:
                        raise self._wrap(err, conn, sql, bound)
                yield batch

    def _observe(
        self,
        observer: Observer | None,
        sql: str,
        start: float,
        rows: int | None,
        status: CacheStats | None = None,
    ) -> None:
        """Hand one completed statement to `observer`. Captured by the caller at start,
        not re-read here, so an observer attached mid-statement cannot see a 0.0 start.
        Timing is the driver round trip, not hydration.
        """
        if observer is not None:
            observer(sql, perf_counter() - start, rows, status)


class _ManyContext:
    """What `dialect._deliver_insertmanyvalues_batches` reads from Core's execution
    context and from its cursor; one object stands in for both.
    """

    def __init__(
        self,
        compiled: Any,
        values: list[dict[str, Any]],
        schema_map: Any,
        page_size: int | None,
    ):
        self.compiled = compiled
        self.compiled_parameters = values
        self.execution_options: dict[str, Any] = {"schema_translate_map": schema_map or {}}
        if page_size is not None:
            self.execution_options["insertmanyvalues_page_size"] = page_size
        self.description: list[Any] = []
        self.fetched: Any = ()
        self._insertmanyvalues_rows: list[Any] = []

    def fetchall_for_returning(self, cursor: Any) -> Any:
        return self.fetched


def _frames_to_caller() -> int:
    """The `stacklevel` that makes a warning name the line outside rowform that ran
    the statement; the depth differs per entry point.
    """
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and frame.f_globals.get("__package__") == __package__:
        frame, level = frame.f_back, level + 1
    return level


def _column_keys(statement: Any, params: Any) -> tuple[str, ...] | None:
    """The sorted parameter keys an INSERT/UPDATE is compiled for, or None: a
    SELECT binds by name, so keying its cache on them would only fragment it.
    """
    if not (getattr(statement, "is_insert", False) or getattr(statement, "is_update", False)):
        return None
    # No parameters is no keys, not "every column": Core then writes only what
    # the statement names and the defaults.
    if not params:
        return ()
    first = params[0] if isinstance(params, (list, tuple)) else params
    return tuple(sorted(first))
