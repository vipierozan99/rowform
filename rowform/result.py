"""The compatibility track: rowform's hydrated rows inside SQLAlchemy's own `Result`.

Rows are handed to `IteratorResult` as they are, with `_source_supports_scalars`
saying whether each item is a whole row or a scalar to wrap only if asked — so
`.scalars()` over a single model builds no `Row` at all. Both that flag and `SimpleResultMetaData`
are SQLAlchemy-private; the flag is spelled `source_supports_scalars` on
`ChunkedIteratorResult`, upstream's inconsistency.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from sqlalchemy.engine.result import (
    ChunkedIteratorResult,
    IteratorResult,
)
from sqlalchemy.util import await_only

from .errors import PlanError
from .planner import Plan, width


def keys_for(plan: Plan, names: list[str]) -> list[str]:
    """Column labels for one statement's rows: a model or `rf.row()` by its class name, as
    the ORM does; a scalar by Core's own key for it (`names`, its `Result.keys()`).
    """
    if len(names) != len(plan.columns):
        raise PlanError(
            f"the statement plans {len(plan.columns)} columns but Core returned "
            f"{len(names)}; refusing to hydrate rather than mis-assign fields"
        )
    keys: list[str] = []
    offset = 0
    for entity in plan.entities:
        if entity[0] != "column":
            keys.append(entity[1].__name__)
            offset += width(entity)
            continue
        name = names[offset]
        # The compiler deduplicates against a model's columns too, which the row
        # does not show: `select(Author, Book.id)` keeps `id`, as the ORM does.
        own = getattr(entity[1], "key", None)
        if own and name != own and name.startswith(f"{own}_") and own not in keys:
            name = own
        keys.append(name)
        offset += 1
    return keys


class _Result(IteratorResult):
    """`IteratorResult` plus `rowcount` and `returns_rows`, which a `CursorResult` carries."""

    def __init__(
        self,
        metadata: Any,
        iterator: Iterator[Any],
        rowcount: int = -1,
        *,
        _source_supports_scalars: bool = False,
    ):
        super().__init__(metadata, iterator, _source_supports_scalars=_source_supports_scalars)
        self._rowform_rowcount = rowcount

    @property
    def rowcount(self) -> int:
        return self._rowform_rowcount

    @property
    def returns_rows(self) -> bool:
        return True


def _scalar_source(plan: Plan) -> bool:
    """Whether each hydrated item can always stand in for its row. `IteratorResult`
    reads a bare `None` from a scalar source as "no more rows", so a lone slot that
    can hydrate to `None` (a column, or an outer-joined model) may not.
    """
    if plan.wrap:
        return False
    entity = plan.entities[0]
    return entity[0] == "row" or (entity[0] == "model" and not entity[3])


def _as_rows(plan: Plan, hydrated: list[Any]) -> list[Any]:
    if plan.wrap or _scalar_source(plan):
        return hydrated
    return [(item,) for item in hydrated]


def result_for(plan: Plan, metadata: Any, hydrated: list[Any], rowcount: int) -> _Result:
    # A lone slot that could be `None` but is not in this batch keeps the scalar
    # source, so `.scalars()` builds no `Row`; `None in` is a C-level scan.
    scalars = not plan.wrap and (_scalar_source(plan) or None not in hydrated)
    return _Result(
        metadata,
        iter(hydrated if plan.wrap or scalars else [(item,) for item in hydrated]),
        rowcount,
        _source_supports_scalars=scalars,
    )


class _OnClose:
    """Stands in for the `raw` result `IteratorResult` soft-closes when it is
    exhausted or closed, so the stream's source closes with it, once."""

    __slots__ = ("_close",)

    def __init__(self, close: Callable[[], None]):
        self._close: Callable[[], None] | None = close

    def _soft_close(self, hard: bool = False, **kw: Any) -> None:
        close, self._close = self._close, None
        if close is not None:
            close()


def chunked_result(
    plan: Plan,
    metadata: Any,
    make_chunks: Callable[[int | None], AsyncIterator[list[Any]]],
    on_close: Callable[[], None],
) -> ChunkedIteratorResult:
    """A streaming `Result` fed by an async generator. `AsyncResult` runs the sync
    `Result` inside `greenlet_spawn`, which is what makes `await_only` legal here,
    in `make_chunks` and in `on_close` alike.
    """

    def sync_chunks(size: int | None) -> Iterator[list[Any]]:
        # Called now, not on first read: `make_chunks` learns at once that a new
        # `yield_per` has replaced the generator before it.
        iterator = make_chunks(size)

        def rows() -> Iterator[list[Any]]:
            while True:
                try:
                    yield _as_rows(plan, await_only(iterator.__anext__()))
                except StopAsyncIteration:
                    return

        return rows()

    return ChunkedIteratorResult(
        metadata,
        sync_chunks,
        source_supports_scalars=_scalar_source(plan),
        raw=_OnClose(on_close),  # pyright: ignore[reportArgumentType]
    )
