"""rowform's reads on an `AsyncConnection` the caller opened, two ways.

Methods spelled as SQLAlchemy spells them (`execute`, `scalars`, `stream`) behave
as SQLAlchemy's do: `execute()` hands rowform's hydrated rows to SQLAlchemy's own
`Result` (`result.py`). Methods spelled `fetch_*` are rowform's and return plain
hydrated objects with no `Row`.

The connection and its lifetime are the caller's (or `Engine.connect()`'s); the
few transaction methods here are `AsyncConnection`'s, forwarded under its names.
"""

from __future__ import annotations

import contextvars
from collections.abc import Sequence
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, TypeVar, overload

from sqlalchemy import Select
from sqlalchemy.ext.asyncio import AsyncResult, AsyncScalarResult
from sqlalchemy.util import await_only

from . import result as _result
from .errors import ConfigurationError, StatementError
from .query import CoreQuery, _one_row, _require_rows, _returns_rows

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.engine import Result, ScalarResult
    from sqlalchemy.ext.asyncio import AsyncConnection, AsyncTransaction

# One type variable per selected entity — the same per-arity overloads the engine
# carries, because the hot track's exact typing is half of why it exists.
R = TypeVar("R")
R2 = TypeVar("R2")
R3 = TypeVar("R3")
R4 = TypeVar("R4")


class Connection:
    """rowform over `sa_connection`, an `AsyncConnection` from the engine `engine`
    wraps (or an `execution_options()` copy of it): `Connection(db, await
    session.connection())` reads inside a session's transaction. Flush the session
    first; nothing here autoflushes.
    """

    __slots__ = ("_engine", "sa_connection")

    def __init__(self, engine: Any, sa_connection: AsyncConnection):
        if not _descends(sa_connection.engine.sync_engine, engine.sa_engine.sync_engine):
            raise ConfigurationError(
                f"that connection is not from this rf.Engine's engine "
                f"({engine.sa_engine.url!r}); wrap the engine it came from"
            )
        self._engine = engine
        #: SQLAlchemy's connection; its transaction is the caller's.
        self.sa_connection = sa_connection

    def _options(self) -> Any:
        """The connection's execution options, read per COPY: the caller can change
        them on its own handle at any time.
        """
        return self.sa_connection.sync_connection.get_execution_options()  # pyright: ignore[reportOptionalMemberAccess]

    # --- the transaction, as `AsyncConnection` spells it ----------------------

    def begin_nested(self) -> AsyncTransaction:
        """A SAVEPOINT: `async with conn.begin_nested():`."""
        return self.sa_connection.begin_nested()

    async def commit(self) -> None:
        await self.sa_connection.commit()

    async def rollback(self) -> None:
        await self.sa_connection.rollback()

    def in_transaction(self) -> bool:
        return self.sa_connection.in_transaction()

    # --- compatibility track -------------------------------------------------

    async def execute(self, statement: Any, parameters: Any = None, **params: Any) -> Result[Any]:
        """Run `statement` through Core and return a SQLAlchemy `Result`. `parameters`
        is a dict, or a list of dicts for an executemany; `**params` is rowform's
        extension and merges into it. A statement rowform does not plan (no rows, a
        `text()`) returns Core's own `Result`.
        """
        engine = self._engine
        if isinstance(parameters, (list, tuple)):
            if params:
                raise StatementError(
                    "**params cannot be combined with a sequence of parameter sets; "
                    "each set is its own, so there is nothing for them to merge into. "
                    f"Put {', '.join(sorted(params))} in every dict instead."
                )
        else:
            parameters = {**(parameters or {}), **params} or None
        result, run, statement = await engine._execute(self.sa_connection, statement, parameters)
        if not (result.returns_rows and _returns_rows(statement)):
            engine._observe(run, None, result)
            return result
        shape = engine._shape(statement, result)
        rows = result.all()
        engine._observe(run, len(rows), result)
        return _result.result_for(shape.plan, shape.metadata, shape.hydrate(rows), result.rowcount)

    async def scalar(self, statement: Any, parameters: Any = None, **params: Any) -> Any:
        return (await self.execute(statement, parameters, **params)).scalar()

    async def scalars(
        self, statement: Any, parameters: Any = None, **params: Any
    ) -> ScalarResult[Any]:
        return (await self.execute(statement, parameters, **params)).scalars()

    async def stream(
        self, statement: Any, parameters: Any = None, *, chunk: int = 1000, **params: Any
    ) -> AsyncResult[Any]:
        """`AsyncResult` over Core's stream, with rowform hydrating each chunk.
        `chunk` is rowform's spelling of `yield_per`.
        """
        engine = self._engine
        if chunk < 1:
            raise ConfigurationError(f"chunk must be at least 1, got {chunk}")
        statement = _require_rows(statement)
        bound = {**(parameters or {}), **params} or None
        result, run, statement = await engine._execute(
            self.sa_connection, statement, bound, stream=chunk
        )
        try:
            shape = engine._shape(statement, result)
        except BaseException:
            await result.close()
            raise
        total = 0
        reported = False
        current = 0

        def report() -> None:
            nonlocal reported
            if not reported:
                reported = True
                engine._observe(run, total, result)

        def close() -> None:
            # Closing ours closes Core's cursor, read to the end or not at all.
            await_only(result.close())
            report()

        def chunks(size: int | None) -> AsyncIterator[list[Any]]:
            # A new `yield_per` replaces the generator mid-stream; only the stream's
            # latest one may report it as ended when finalised.
            nonlocal current
            current += 1
            return read(size, current)

        async def read(size: int | None, generation: int) -> AsyncIterator[list[Any]]:
            nonlocal total
            # Not `size or chunk`: an explicit 0 must reach the guard.
            wanted = size if size is not None else chunk
            try:
                if wanted < 1:
                    raise ConfigurationError(f"chunk must be at least 1, got {wanted}")
                async for part in _partitions(run, result, wanted):
                    total += len(part)
                    yield shape.hydrate(part)
            except Exception:
                # A failed read ends the stream; on sqlite an open cursor would hold
                # the lock other connections' writes wait on.
                await result.close()
                raise
            finally:
                if generation == current:
                    report()

        # `yield_per` is what Core's stream carries, and what sizes `partitions()`
        # and `fetchmany()` when the caller gives none.
        hydrated = _result.chunked_result(shape.plan, shape.metadata, chunks, close)
        return AsyncResult(hydrated.yield_per(chunk))

    async def stream_scalars(
        self, statement: Any, parameters: Any = None, *, chunk: int = 1000, **params: Any
    ) -> AsyncScalarResult[Any]:
        return (await self.stream(statement, parameters, chunk=chunk, **params)).scalars()

    # --- hot track -----------------------------------------------------------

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
        """Hydrated rows, with no `Result` and no `Row` between them and you. One
        selected entity yields that entity; two or more yield a tuple (`planner.py`).
        """
        return await self._engine._fetch(self.sa_connection, _require_rows(statement), params)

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
        """The first row, or None — narrowed to `LIMIT 1` where that is safe."""
        rows = await self.fetch_all(_one_row(statement), **params)
        return rows[0] if rows else None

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
        """`Engine.fetch_iter` on this connection."""
        return self._fetch_iter(statement, chunk, params)

    async def _fetch_iter(
        self, statement: Any, chunk: int, params: dict[str, Any]
    ) -> AsyncIterator[Any]:
        async with aclosing(
            self._engine._iterate(statement, chunk, params, self.sa_connection)
        ) as rows:
            async for row in rows:
                yield row

    # --- extensions ----------------------------------------------------------

    async def copy_in(
        self,
        table: Any,
        rows: Sequence[dict[str, Any]],
        *,
        columns: Sequence[str] | None = None,
    ) -> int:
        """Bulk-load through the server's COPY path, in this connection's transaction,
        begun here if it has none, as Core begins one for a statement.
        """
        engine = self._engine
        conn = self.sa_connection
        if not conn.in_transaction():
            await conn.begin()
        if engine.driver.defers_transaction:
            await engine.driver.enter_transaction(conn)
        dbapi_connection = (await conn.get_raw_connection()).dbapi_connection
        native = engine.driver.native(dbapi_connection)
        try:
            return await engine._copy_in(native, table, rows, columns, self._options())
        except Exception as err:
            # Core never sees COPY's error, so it cannot invalidate a dead connection.
            if engine._is_disconnect(err, dbapi_connection):
                await conn.invalidate()
            raise

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.sa_connection!r}>"


class _Run:
    """One rowform statement going through Core, as its cursor events see it."""

    __slots__ = ("caller", "engine", "start", "statements")

    def __init__(self, engine: Any, caller: Any = None):
        self.engine = engine
        #: `[sql, seconds]` per statement Core sent for this execute.
        self.statements: list[list[Any]] = []
        self.start = 0.0
        #: The frame outside rowform that ran an unprepared statement, which an
        #: `UncacheableStatementWarning` names; `None` once warned, or if prepared.
        self.caller = caller


#: The rowform statement this task is running, for the engine's cursor events.
_RUNNING: contextvars.ContextVar[_Run | None] = contextvars.ContextVar(
    "rowform_running", default=None
)


def _descends(sync_engine: Any, root: Any) -> bool:
    """Whether `sync_engine` is `root` or an `execution_options()` copy of it, whose
    events include `root`'s: one that only shares its pool fires none of them.
    `OptionEngine._proxied` is SQLAlchemy-private."""
    while sync_engine is not root:
        sync_engine = getattr(sync_engine, "_proxied", None)
        if sync_engine is None:
            return False
    return True


async def _partitions(run: _Run, result: Any, size: int) -> AsyncIterator[list[Any]]:
    """`result.partitions(size)`, each fetch marked as this statement's, so the
    engine's error hook can tell a cancelled fetch is rowform's."""
    parts = result.partitions(size)
    while True:
        token = _RUNNING.set(run)
        try:
            part = await anext(parts)
        except StopAsyncIteration:
            return
        finally:
            _RUNNING.reset(token)
        yield part
