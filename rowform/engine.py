"""`rf.Engine`: rowform's read/write layer over a SQLAlchemy `AsyncEngine`.

SQLAlchemy owns the pool, the transactions, the schema and every statement:
rowform executes through `AsyncConnection`, as Core code does, and builds
dataclasses from the rows Core has decoded. That is what lets a read run inside a
caller's own session transaction (`connect(bind=...)`). rowform never opens or
disposes the engine.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import warnings
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import AbstractContextManager, aclosing, asynccontextmanager, nullcontext
from time import perf_counter
from typing import Any, TypeVar, overload

import sqlalchemy as sa
from sqlalchemy import Select, event
from sqlalchemy.engine.interfaces import CacheStats
from sqlalchemy.engine.result import SimpleResultMetaData
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncResult
from sqlalchemy.util import await_only

from .compile import compile_hydrator
from .connection import _ACTIVE, _RUNNING, Connection, _partitions, _Run
from .drivers import Driver, driver_for
from .errors import (
    ConfigurationError,
    EngineStateError,
    UncacheableStatementWarning,
)
from .planner import models_selected, plan
from .query import CoreQuery, _one_row, _require_rows, _statement
from .result import keys_for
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
        self._plans: weakref.WeakKeyDictionary[Any, dict[Any, _Shape]] = weakref.WeakKeyDictionary()
        sync = engine.sync_engine
        event.listen(sync, "before_cursor_execute", self._before)
        event.listen(sync, "after_cursor_execute", self._after)
        event.listen(sync, "handle_error", self._error)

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
    def prepare(self, statement: Select[R, R2, R3, R4]) -> CoreQuery[tuple[R, R2, R3, R4]]: ...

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

    @property
    def cached_statements(self) -> int:
        """How many statement shapes are held: one per statement Core has cached."""
        return sum(len(per) for per in self._plans.values())

    # --- reads --------------------------------------------------------------

    @overload
    async def fetch_all(self, statement: CoreQuery[R], **params: Any) -> list[R]: ...

    @overload
    async def fetch_all(self, statement: Select[R], **params: Any) -> list[R]: ...

    @overload
    async def fetch_all(self, statement: Select[R, R2], **params: Any) -> list[tuple[R, R2]]: ...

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
        tell; past four entities the row is `Any`. A one-shot runs in a scope of its
        own, committed if it writes.
        """
        self._reject_if_in_transaction("fetch_all")
        statement = _require_rows(statement)
        async with self._oneshot(statement) as sa_conn:
            return await self._fetch(sa_conn, statement, params)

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
        """The same rows as `fetch_all`, `chunk` at a time, through Core's stream.
        The connection is held for the whole iteration; leaving the `async for` early
        closes the cursor.
        """
        self._reject_if_in_transaction("fetch_iter")
        return self._iterate(statement, chunk, params, None)

    async def _iterate(
        self, statement: Any, chunk: int, params: dict[str, Any], sa_conn: Any
    ) -> AsyncGenerator[Any, None]:
        """Shared by `Engine.fetch_iter` and `Connection.fetch_iter`; no `sa_conn`
        means a scope of its own."""
        if chunk < 1:
            raise ConfigurationError(f"chunk must be at least 1, got {chunk}")
        statement = _require_rows(statement)
        if sa_conn is not None:
            async with aclosing(self._stream_rows(sa_conn, statement, params, chunk)) as rows:
                async for row in rows:
                    yield row
            return
        async with (
            self._oneshot(statement) as own,
            aclosing(self._stream_rows(own, statement, params, chunk)) as rows,
        ):
            async for row in rows:
                yield row

    async def _stream_rows(
        self, sa_conn: AsyncConnection, statement: Any, params: dict[str, Any], chunk: int
    ) -> AsyncGenerator[Any, None]:
        result, run = await self._execute(sa_conn, statement, params or None, stream=chunk)
        shape = self._shape(statement, result)
        total = 0
        try:
            async for part in _partitions(run, result, chunk):
                total += len(part)
                for row in shape.hydrate(part):
                    yield row
        finally:
            await result.close()
            # One call per stream, rows actually delivered; in `finally` so an
            # abandoned iteration is still reported.
            self._observe(run, total, result)

    @overload
    async def fetch_one(self, statement: CoreQuery[R], **params: Any) -> R | None: ...

    @overload
    async def fetch_one(self, statement: Select[R], **params: Any) -> R | None: ...

    @overload
    async def fetch_one(self, statement: Select[R, R2], **params: Any) -> tuple[R, R2] | None: ...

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
        statement = _require_rows(_one_row(_statement(statement)))
        async with self._oneshot(statement) as sa_conn:
            rows = await self._fetch(sa_conn, statement, params)
        return rows[0] if rows else None

    # --- writes -------------------------------------------------------------

    async def execute(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """Run a statement in a scope of its own and return a SQLAlchemy `Result`.
        Anything but a SELECT is committed, an executemany too.
        """
        self._reject_if_in_transaction("execute")
        return await self._execute_scoped(statement, parameters, params)

    async def _execute_scoped(self, statement: Any, parameters: Any, params: dict[str, Any]) -> Any:
        """`execute()` past the in-transaction guard, so `scalar()`/`scalars()` share it."""
        statement = _statement(statement)
        commit = isinstance(parameters, (list, tuple)) or not getattr(statement, "is_select", False)
        async with self._scope(commit=commit) as conn:
            return await conn.execute(statement, parameters, **params)

    async def scalar(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """`execute(...).scalar()`, in a scope of its own."""
        self._reject_if_in_transaction("scalar")
        return (await self._execute_scoped(statement, parameters, params)).scalar()

    async def scalars(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """`execute(...).scalars()`, in a scope of its own; rows are already buffered."""
        self._reject_if_in_transaction("scalars")
        return (await self._execute_scoped(statement, parameters, params)).scalars()

    async def execute_many(self, statement: Any, params: Sequence[dict[str, Any]]) -> Any:
        """One statement, many parameter sets, as Core's executemany."""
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
        processors = [column.type._cached_bind_processor(self.dialect) for column in selected]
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
        if observer is not None:
            observer(label, perf_counter() - start, copied, None)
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
    async def _oneshot(self, statement: Any) -> AsyncIterator[AsyncConnection]:
        """A one-shot's own scope: committed unless the statement is a SELECT."""
        async with self._checkout(commit=not getattr(statement, "is_select", False)) as (
            sa_conn,
            _,
        ):
            yield sa_conn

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
    async def connect(
        self, bind: Any = None, **execution_options: Any
    ) -> AsyncIterator[Connection]:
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

    async def _execute(
        self, sa_conn: AsyncConnection, statement: Any, parameters: Any, *, stream: int = 0
    ) -> tuple[Any, _Run]:
        """Run `statement` through Core: `stream` is the `yield_per` of a stream."""
        run = _Run(self)
        token = _RUNNING.set(run)
        try:
            if stream:
                result = await sa_conn.stream(
                    statement, parameters, execution_options={"yield_per": stream}
                )
            else:
                result = await sa_conn.execute(statement, parameters)
        finally:
            _RUNNING.reset(token)
        if _context(result).cache_hit is CacheStats.NO_CACHE_KEY:
            warnings.warn(
                f"SQLAlchemy gave this statement no cache key, so it is compiled on "
                f"every call: {run.statements[-1][0] if run.statements else statement}",
                UncacheableStatementWarning,
                stacklevel=_frames_to_caller(),
            )
        return result, run

    async def _fetch(self, sa_conn: AsyncConnection, statement: Any, params: Any) -> list[Any]:
        result, run = await self._execute(sa_conn, statement, params or None)
        return self._decoded(self._shape(statement, result), result, run)

    def _decoded(self, shape: _Shape, result: Any, run: _Run) -> list[Any]:
        """Hydrated from the cursor's rows rather than Core's `Row`s: Core's async
        adapters have fetched them by the time `execute()` returns, and a `Row` per
        row is the cost this skips. `CursorResult.cursor` is SQLAlchemy's."""
        if result.context.executemany:
            # insertmanyvalues: Core gathers the rows of every batch itself.
            rows = result.all()
            self._observe(run, len(rows), result)
            return shape.hydrate(rows)
        cursor = result.cursor
        hydrate = shape.raw(self.dialect, [column[1] for column in cursor.description])
        rows = cursor.fetchall()
        result.close()
        self._observe(run, len(rows), result)
        return hydrate(rows)

    def _shape(self, statement: Any, result: Any) -> _Shape:
        """How rows of `statement` hydrate, kept per compiled statement Core cached
        and the models it selects (`alias(of=)` is not in Core's cache key)."""
        compiled = _context(result).compiled
        per = self._plans.get(compiled)
        if per is None:
            per = self._plans[compiled] = {}
        models = models_selected(statement)
        shape = per.get(models)
        if shape is None:
            shape = per[models] = _Shape(statement, compiled, list(result.keys()))
        elif self._verify and _context(result).cache_hit is CacheStats.CACHE_HIT:
            verify(compiled, shape.plan, statement)
        return shape

    def _before(self, conn, cursor, statement, parameters, context, executemany) -> None:
        run = _RUNNING.get()
        if run is None or run.engine is not self:
            return
        run.statements.append([statement, 0.0])
        around = self.around
        if around is not None:
            run.around = around(statement)
            run.around.__enter__()
        run.start = perf_counter()

    def _after(self, conn, cursor, statement, parameters, context, executemany) -> None:
        run = _RUNNING.get()
        if run is None or run.engine is not self:
            return
        run.statements[-1][1] = perf_counter() - run.start
        if run.around is not None:
            around, run.around = run.around, None
            around.__exit__(None, None, None)

    def _error(self, context: Any) -> None:
        run = _RUNNING.get()
        if run is None or run.engine is not self:
            return
        if isinstance(context.original_exception, asyncio.CancelledError):
            # Core invalidates the connection next, and closing aiosqlite's queues
            # behind the statement still running in its thread: interrupt it first.
            dbapi_connection = context.connection.connection.dbapi_connection
            await_only(self.driver.on_cancelled(self.driver.native(dbapi_connection)))
        if run.around is None:
            return
        around, run.around = run.around, None
        # The exception as the caller will see it, once Core has wrapped it.
        err = context.sqlalchemy_exception or context.original_exception
        around.__exit__(type(err), err, err.__traceback__)

    def _around(self, sql: str) -> AbstractContextManager[Any]:
        around = self.around
        return _NO_AROUND if around is None else around(sql)

    def _observe(self, run: _Run, rows: int | None, result: Any) -> None:
        """Hand each statement Core sent to the observer: the driver's time, from
        Core's cursor events, and what Core's cache did. Rows are counted per
        execute, so a batched executemany reports none per batch."""
        observer = self.observer
        if observer is None:
            return
        cache = _context(result).cache_hit
        if len(run.statements) > 1:
            rows = None
        for sql, seconds in run.statements:
            observer(sql, seconds, rows, cache)


class _Shape:
    __slots__ = ("_codes", "_raw", "hydrate", "metadata", "plan")

    def __init__(self, statement: Any, compiled: Any, keys: list[str]):
        self.plan = plan(statement, compiled)
        #: For rows Core has decoded (a stream's).
        self.hydrate = compile_hydrator(self.plan, None, [None] * len(keys))
        self.metadata = SimpleResultMetaData(keys_for(self.plan, keys))
        self._raw: Any = None
        self._codes: Any = None

    def raw(self, dialect: Any, codes: list[Any]) -> Any:
        """For the cursor's own rows: decoded by the result processors Core would
        run, chosen by the DBAPI type codes, so it is built again if they change."""
        if codes != self._codes:
            self._raw = compile_hydrator(self.plan, dialect, codes)
            self._codes = codes
        return self._raw


def _context(result: Any) -> Any:
    """The execution context of a `CursorResult`, or of the one an `AsyncResult`
    wraps (`_real_result`, SQLAlchemy-private)."""
    if isinstance(result, AsyncResult):
        result = result._real_result
    return result.context


def _frames_to_caller() -> int:
    """The `stacklevel` that makes a warning name the line outside rowform that ran
    the statement; the depth differs per entry point.
    """
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and frame.f_globals.get("__package__") == __package__:
        frame, level = frame.f_back, level + 1
    return level
