"""The `fetch_*` reads, shared by `Engine` (a connection per call) and `Connection`."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, TypeVar, TypeVarTuple, overload

from sqlalchemy import Select

from .errors import ConfigurationError
from .query import CoreQuery, _one_row, _require_rows

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncConnection

    from .engine import Engine

# `Select[*Ts]` alone would overlap `Select[R]`, so two or more are spelled R, R2, *Ts.
R = TypeVar("R")
R2 = TypeVar("R2")
Ts = TypeVarTuple("Ts")


class Reads:
    """rowform's reads: plain hydrated objects, with no `Result` and no `Row`.

    The statement decides the row: one selected entity yields that entity
    (`select(User)` -> `User`, `select(User.name)` -> `str`); two or more yield a tuple.
    The overloads say the same by arity, which is the most a checker can tell.
    """

    __slots__ = ()

    if TYPE_CHECKING:
        _engine: Engine

        def _on(self, statement: Any) -> AbstractAsyncContextManager[AsyncConnection]:
            """The connection `statement` runs on, for as long as it is read."""
            ...

    @overload
    async def fetch_all(self, statement: CoreQuery[R], **params: Any) -> list[R]: ...

    @overload
    async def fetch_all(self, statement: Select[R], **params: Any) -> list[R]: ...

    @overload
    async def fetch_all(
        self, statement: Select[R, R2, *Ts], **params: Any
    ) -> list[tuple[R, R2, *Ts]]: ...

    @overload
    async def fetch_all(self, statement: Any, **params: Any) -> list[Any]: ...

    async def fetch_all(self, statement: Any, **params: Any) -> Any:
        """Hydrated rows: an entity each, or a tuple for two or more selected.
        `**params` supplies the statement's `bindparam()` values. On an `Engine` it runs
        on a connection of its own, committed if it writes.
        """
        statement = _require_rows(statement)
        async with self._on(statement) as sa_conn:
            return await self._engine._fetch(sa_conn, statement, params)

    @overload
    async def fetch_one(self, statement: CoreQuery[R], **params: Any) -> R | None: ...

    @overload
    async def fetch_one(self, statement: Select[R], **params: Any) -> R | None: ...

    @overload
    async def fetch_one(
        self, statement: Select[R, R2, *Ts], **params: Any
    ) -> tuple[R, R2, *Ts] | None: ...

    @overload
    async def fetch_one(self, statement: Any, **params: Any) -> Any: ...

    async def fetch_one(self, statement: Any, **params: Any) -> Any:
        """The first row, or None, shaped as `fetch_all` shapes it.

        Narrowed to `LIMIT 1` where that is safe (`_one_row`). For one column of the
        row, narrow the statement with `with_only_columns` instead.
        """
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
        self, statement: Select[R, R2, *Ts], *, chunk: int = ..., **params: Any
    ) -> AsyncIterator[tuple[R, R2, *Ts]]: ...

    @overload
    def fetch_iter(
        self, statement: Any, *, chunk: int = ..., **params: Any
    ) -> AsyncIterator[Any]: ...

    def fetch_iter(self, statement: Any, *, chunk: int = 1000, **params: Any) -> Any:
        """The same rows as `fetch_all`, `chunk` at a time, through Core's stream.
        The connection is held for the whole iteration; leaving the `async for` early
        closes the cursor.
        """
        return self._iterate(statement, chunk, params)

    async def _iterate(
        self, statement: Any, chunk: int, params: dict[str, Any]
    ) -> AsyncIterator[Any]:
        if chunk < 1:
            raise ConfigurationError(f"chunk must be at least 1, got {chunk}")
        statement = _require_rows(statement)
        async with (
            self._on(statement) as sa_conn,
            aclosing(self._engine._stream_rows(sa_conn, statement, params, chunk)) as rows,
        ):
            async for row in rows:
                yield row
