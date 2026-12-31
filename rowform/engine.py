"""`rf.Engine`: rowform's read/write layer over a SQLAlchemy `AsyncEngine`.

SQLAlchemy owns the pool, the transactions, the schema and every statement:
rowform executes through `AsyncConnection`, as Core code does, and builds
dataclasses from the rows Core has decoded. That is what lets a read run inside a
caller's own transaction, on the `AsyncConnection` it opened (`rf.Connection`);
`begin()` and `connect()` are `AsyncEngine`'s, read through rowform.
rowform never opens or disposes the engine.
"""

from __future__ import annotations

import asyncio
import sys
import warnings
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import aclosing, asynccontextmanager
from time import perf_counter
from typing import Any, TypeVar, overload

import sqlalchemy as sa
from sqlalchemy import Select, event
from sqlalchemy.engine.interfaces import CacheStats
from sqlalchemy.engine.result import SimpleResultMetaData
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncResult

from .compile import compile_hydrator
from .connection import _RUNNING, Connection, _partitions, _Run
from .drivers import Driver, driver_for
from .errors import ConfigurationError, UncacheableStatementWarning
from .planner import models_selected, plan
from .query import CoreQuery, _one_row, _require_rows, _statement
from .result import keys_for

#: Called after every statement with the SQL, the round-trip seconds, the row
#: count (`None` for a statement that returns none, or for each of several statements
#: one execute sent), and what Core's statement cache did, in its `CacheStats`
#: (`None` for a COPY).
Observer = Callable[[str, float, "int | None", "CacheStats | None"], None]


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
    ):
        if not isinstance(engine, AsyncEngine):
            raise ConfigurationError(
                f"rf.Engine wraps a SQLAlchemy AsyncEngine, got {type(engine).__name__}. "
                f"Build one with create_async_engine(url) and hand it here; rowform "
                f"does not open connections of its own."
            )
        #: The wrapped engine; never opened or disposed here.
        self.sa_engine = engine
        self.driver: Driver = driver_for(engine.dialect)
        #: Reassignable at any time; `None` disables it. Exceptions it raises are
        #: not caught — it runs on the caller's path.
        self.observer = observer
        # Keyed by Core's compiled statement, so a shape goes when Core evicts it.
        self._plans: weakref.WeakKeyDictionary[Any, dict[Any, _Shape]] = weakref.WeakKeyDictionary()
        #: Connections on which a SELECT wrote through a CTE; see `_oneshot`.
        self._writing: weakref.WeakSet[AsyncConnection] = weakref.WeakSet()
        self._root = _hook(engine.sync_engine)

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
        """`statement` compiled for this engine's dialect, typed by the rows it
        hydrates into. It runs as the statement itself would, through Core's cache;
        what preparing adds is `.sql`, `.entities`, and no `UncacheableStatementWarning`
        for a statement meant to compile per call.
        """
        return CoreQuery(statement, self.dialect)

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
        tell; past four entities the row is `Any`. A one-shot runs on a connection of its
        own, committed if it writes.
        """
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
        return self._iterate(statement, chunk, params, None)

    async def _iterate(
        self, statement: Any, chunk: int, params: dict[str, Any], sa_conn: Any
    ) -> AsyncGenerator[Any, None]:
        """Shared by `Engine.fetch_iter` and `Connection.fetch_iter`; no `sa_conn`
        means a connection of its own."""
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
        result, run, statement = await self._execute(
            sa_conn, statement, params or None, stream=chunk
        )
        try:
            shape = self._shape(statement, result)
        except BaseException:
            await result.close()
            raise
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
        statement = _require_rows(_one_row(statement))
        async with self._oneshot(statement) as sa_conn:
            rows = await self._fetch(sa_conn, statement, params)
        return rows[0] if rows else None

    # --- writes -------------------------------------------------------------

    async def execute(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """Run a statement on a connection of its own and return a SQLAlchemy `Result`.
        Anything that writes is committed, an executemany too.
        """
        many = isinstance(parameters, (list, tuple))
        async with self._oneshot(statement, commit=many) as sa_conn:
            return await Connection(self, sa_conn).execute(statement, parameters, **params)

    async def scalar(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """`execute(...).scalar()`, on a connection of its own."""
        return (await self.execute(statement, parameters, **params)).scalar()

    async def scalars(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        """`execute(...).scalars()`, on a connection of its own; rows are already buffered."""
        return (await self.execute(statement, parameters, **params)).scalars()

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
        run.
        """
        async with self.sa_engine.begin() as sa_conn:
            return await Connection(self, sa_conn).copy_in(table, rows, columns=columns)

    async def _copy_in(
        self,
        conn: Any,
        table: sa.Table,
        rows: Sequence[dict[str, Any]],
        columns: Sequence[str] | None,
        options: Any,
    ) -> int:
        if not rows:
            return 0
        # COPY is not compiled, so the schema is translated here, from the
        # connection's execution options as a statement's would be.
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
        try:
            copied = await self.driver.copy_in(
                conn, table, schema, [c.name for c in selected], records
            )
        except self.driver.errors as err:
            raise self._wrap(err, label)
        if observer is not None:
            observer(label, perf_counter() - start, copied, None)
        return copied

    # --- connections ------------------------------------------------------

    @asynccontextmanager
    async def connect(self, **execution_options: Any) -> AsyncIterator[Connection]:
        """`AsyncEngine.connect()`, read through rowform: commit-as-you-go, the first
        statement autobegins and leaving without `commit()` rolls back.
        `execution_options` reach `AsyncConnection.execution_options()`.
        """
        async with self.sa_engine.connect() as sa_conn:
            if execution_options:
                await sa_conn.execution_options(**execution_options)
            yield Connection(self, sa_conn)

    @asynccontextmanager
    async def begin(self, **execution_options: Any) -> AsyncIterator[Connection]:
        """`AsyncEngine.begin()`, read through rowform: commits on a clean exit, rolls
        back on an exception.
        """
        async with self.connect(**execution_options) as conn, conn.sa_connection.begin():
            yield conn

    # --- COPY on the driver connection ----------------------------------------

    def _is_disconnect(self, err: Exception, dbapi_connection: Any) -> bool:
        """Ask the dialect whether `err` means the connection is dead.

        COPY runs on the driver connection, so SQLAlchemy never sees its exception
        and never runs this itself; without it a dead connection goes back into the
        pool. A wrapped error is asked about by its `orig`, and marked
        `connection_invalidated` as SQLAlchemy marks it.
        """
        orig = getattr(err, "orig", err)
        dead = bool(self.dialect.is_disconnect(orig, dbapi_connection, None))
        if dead and isinstance(err, DBAPIError):
            err.connection_invalidated = True
        return dead

    def _wrap(self, err: Exception, sql: str) -> Exception:
        """`err`, a COPY error from the driver, as the `sa.exc.DBAPIError`
        subclass SQLAlchemy's `Connection` would have raised, so `except
        sa.exc.IntegrityError` keeps working. Its `orig` is the DBAPI exception and its
        cause the same, as in SQLAlchemy.
        """
        dbapi = self.dialect.loaded_dbapi
        translated = self.driver.translate(err)
        wrapped = DBAPIError.instance(
            sql,
            None,
            translated,
            dbapi.Error,
            hide_parameters=self.sa_engine.sync_engine.hide_parameters,
            dialect=self.dialect,
        )
        wrapped.__cause__ = translated
        return wrapped

    @asynccontextmanager
    async def _oneshot(
        self, statement: Any, *, commit: bool = False
    ) -> AsyncIterator[AsyncConnection]:
        """A one-shot's own connection: committed if the statement writes. A read ends in
        the pool's rollback, on which psycopg drops the prepared statements a migration
        may have made stale.
        """
        if commit or not getattr(_statement(statement), "is_select", False):
            async with self.sa_engine.begin() as sa_conn:
                yield sa_conn
            return
        async with self.sa_engine.connect() as sa_conn:
            yield sa_conn
            if sa_conn in self._writing:
                await sa_conn.commit()

    # --- shared plumbing ----------------------------------------------------

    async def _execute(
        self, sa_conn: AsyncConnection, query: Any, parameters: Any, *, stream: int = 0
    ) -> tuple[Any, _Run, Any]:
        """Run `query` through Core, a prepared one as its statement: `stream` is the
        `yield_per` of a stream. Returns the statement that ran.
        """
        statement = _statement(query)
        run = _Run(self, _caller() if statement is query else None)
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
        if getattr(statement, "is_select", False):
            # Postgres runs an INSERT in a SELECT's `WITH`. Read off Core's cached compile:
            # walking the statement for one costs every read several percent.
            ctes = _context(result).compiled.ctes
            if ctes and any(cte.element.is_dml for cte in ctes):
                self._writing.add(sa_conn)
        return result, run, statement

    async def _fetch(self, sa_conn: AsyncConnection, statement: Any, params: Any) -> list[Any]:
        result, run, statement = await self._execute(sa_conn, statement, params or None)
        shape = self._shape(statement, result)
        rows = result.all()
        self._observe(run, len(rows), result)
        return shape.hydrate(rows)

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
        return shape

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


def _hook(sync: Any) -> Any:
    """Listen to Core's cursor events once per root engine and return the root.
    Listeners are kept for the engine's lifetime, so one per `rf.Engine` would keep
    every wrapper ever made alive; an `execution_options()` copy fires its root's
    listeners (`_proxied`, SQLAlchemy-private). Each acts on the statement rowform
    is running in this task, if it went through this root.
    """
    while (parent := getattr(sync, "_proxied", None)) is not None:
        sync = parent
    if getattr(sync, "_rowform_hooked", False):
        return sync
    sync._rowform_hooked = True
    root = sync

    def mine() -> _Run | None:
        run = _RUNNING.get()
        return run if run is not None and run.engine._root is root else None

    @event.listens_for(root, "before_cursor_execute")
    def _before(conn, cursor, statement, parameters, context, executemany) -> None:
        if (run := mine()) is not None:
            # Driver SQL, such as a `begin` listener's `BEGIN`, has no cache key to lack.
            compiled = context.compiled is not None
            if compiled and run.caller is not None and context.cache_hit is CacheStats.NO_CACHE_KEY:
                # Before the cursor runs it, so a warning made an error stops a write.
                _warn_uncacheable(run.caller, statement)
                run.caller = None
            run.statements.append([statement, 0.0])
            run.start = perf_counter()

    @event.listens_for(root, "after_cursor_execute")
    def _after(conn, cursor, statement, parameters, context, executemany) -> None:
        if (run := mine()) is not None:
            run.statements[-1][1] = perf_counter() - run.start

    @event.listens_for(root, "handle_error")
    def _error(context: Any) -> None:
        run = mine()
        if run is not None and isinstance(context.original_exception, asyncio.CancelledError):
            # Core invalidates the connection next; see `Driver.on_cancelled`.
            dbapi_connection = context.connection.connection.dbapi_connection
            execution = context.execution_context
            run.engine.driver.on_cancelled(dbapi_connection, execution and execution.cursor)

    return root


class _Shape:
    __slots__ = ("hydrate", "metadata", "plan")

    def __init__(self, statement: Any, compiled: Any, keys: list[str]):
        if compiled.statement is not statement:
            # Core cached this compile from another statement with the same key; the
            # planner matches FROM objects by identity, so it needs this one's.
            compiled = statement.compile(dialect=compiled.dialect)
        self.plan = plan(statement, compiled)
        self.hydrate = compile_hydrator(self.plan, len(keys))
        self.metadata = SimpleResultMetaData(keys_for(self.plan, keys))


def _context(result: Any) -> Any:
    """The execution context of a `CursorResult`, or of the one an `AsyncResult`
    wraps (`_real_result`, SQLAlchemy-private)."""
    if isinstance(result, AsyncResult):
        result = result._real_result
    return result.context


def _caller() -> Any:
    """The frame outside rowform that ran the statement; the depth differs per entry
    point.
    """
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__package__") == __package__:
        frame = frame.f_back
    return frame


def _warn_uncacheable(caller: Any, sql: str) -> None:
    """`warnings.warn` at `caller`'s line: Core's cursor events run in a greenlet,
    whose stack does not reach it."""
    globals_ = caller.f_globals
    warnings.warn_explicit(
        f"SQLAlchemy gave this statement no cache key, so it is compiled on every call: {sql}",
        UncacheableStatementWarning,
        caller.f_code.co_filename,
        caller.f_lineno,
        module=globals_.get("__name__"),
        registry=globals_.setdefault("__warningregistry__", {}),
        module_globals=globals_,
    )
