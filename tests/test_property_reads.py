"""Generated SELECTs over joined, aliased and nested sources, with Core as the oracle.

`test_property_hydration.py` generates values in one table; this generates the
*statement*. The planner decides, from the statement alone, which run of columns
is which model, where a model's run ends, and whether an outer join may leave it
NULL. The fixed matrix in `test_engines.py` and `test_planner.py` covers each
construct once; this composes them: a chain of up to three sources (a table, an
alias, a declared or undeclared subquery, a CTE), joined inner, left or full, a
select list that interleaves whole entities, columns, labels, expressions,
`text()` and a correlated subquery, then WHERE, DISTINCT, UNION ALL, ORDER BY
and LIMIT.

Core runs the same statement and is the oracle for every value and its type.
What Core cannot say is the shape rowform hydrates into, so that is stated here
from the rule the planner documents: a source selected whole is its model, if
one is declared for it, else its columns; a compound select is all columns.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import sqlalchemy as sa
from conftest import Author, Book, Tag, engine_at, examples, pg_url, seeded, sqlite_url
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy.sql.elements import TextClause

import rowform as rf

MODELS = {"author": Author, "book": Book, "tag": Tag}

#: Join paths along the foreign keys, in the order the sources are joined.
CHAINS = [
    ("author",),
    ("book",),
    ("tag",),
    ("author", "book"),
    ("book", "author"),
    ("book", "tag"),
    ("author", "book", "tag"),
    ("tag", "book", "author"),
]

#: Columns an expression can be built on, per role.
INTS = {"author": "id", "book": "author_id", "tag": "book_id"}
TEXTS = {"author": "name", "book": "title", "tag": "label"}


def _col(source: Any, key: str) -> Any:
    return source.c[key] if isinstance(source, sa.FromClause) else getattr(source, key)


def _on(left_role: str, left: Any, right_role: str, right: Any) -> Any:
    pair = {left_role: left, right_role: right}
    if {left_role, right_role} == {"author", "book"}:
        return _col(pair["book"], "author_id") == _col(pair["author"], "id")
    return _col(pair["tag"], "book_id") == _col(pair["book"], "id")


@st.composite
def sources(draw, role: str) -> tuple[Any, Any]:
    """`(source, model it hydrates into when selected whole, or None)`."""
    model = MODELS[role]
    kind = draw(st.sampled_from(["table", "table", "alias", "declared", "subquery", "cte"]))
    if kind == "table":
        return model, model
    if kind == "alias":
        return rf.alias(model), model
    inner = sa.select(model)
    if draw(st.booleans()):
        inner = inner.where(model.id > draw(st.sampled_from([0, 1, 2, 10, 11, 100])))
    if kind == "subquery":
        return inner.subquery(), None
    nested = inner.cte() if kind == "cte" else inner.subquery()
    return rf.alias(model, of=nested), model


@st.composite
def statements(draw) -> dict[str, Any]:
    chain = draw(st.sampled_from(CHAINS))
    picked = [(role, *draw(sources(role))) for role in chain]
    joins = [draw(st.sampled_from(["inner", "left", "full"])) for _ in chain[1:]]

    #: Each selected element with the slot it hydrates into:
    #: ("model", Model, width) or ("column",).
    elements: list[tuple[Any, tuple[Any, ...]]] = []
    for role, source, model in picked:
        how = draw(st.sampled_from(["whole", "whole", "columns", "none"]))
        if how == "whole":
            whole = source.c if isinstance(source, sa.FromClause) else None
            if model is None:
                # Undeclared: Core's row and rowform's are the same columns.
                elements.append((source, ("columns", len(whole))))
            else:
                elements.append((source, ("model", model, len(model.__table__.columns))))
        elif how == "columns":
            keys = draw(
                st.lists(
                    st.sampled_from([c.key for c in MODELS[role].__table__.columns]),
                    min_size=1,
                    max_size=3,
                    unique=True,
                )
            )
            elements += [(_col(source, key), ("column",)) for key in keys]

    for _ in range(draw(st.integers(0, 2))):
        role, source, _model = draw(st.sampled_from(picked))
        extra = draw(st.sampled_from(["label", "upper", "plus", "literal", "text", "count"]))
        if extra == "label":
            element = _col(source, TEXTS[role]).label(f"l_{role}_{len(elements)}")
        elif extra == "upper":
            element = sa.func.upper(_col(source, TEXTS[role]))
        elif extra == "plus":
            element = _col(source, INTS[role]) + 1
        elif extra == "literal":
            element = sa.literal(draw(st.sampled_from([0, "x", True])))
        elif extra == "text":
            element = sa.text("'t'")
        else:
            # Correlated to the outer row: how many books this role's row reaches.
            key = "id" if role == "author" else "author_id"
            if role == "tag":
                element = sa.literal(0)
            else:
                # Its own alias of the books, or a `Book` in the outer FROM would
                # be correlated away and leave the subquery none.
                books = Book.__table__.alias()
                element = (
                    sa.select(sa.func.count(books.c.id))
                    .where(books.c.author_id == _col(source, key))
                    .scalar_subquery()
                )
        elements.append((element, ("column",)))

    if not elements:
        _role, source, model = picked[0]
        width = len(MODELS[picked[0][0]].__table__.columns)
        slot = ("model", model, width) if model is not None else ("columns", width)
        elements.append((source, slot))
    elements = draw(st.permutations(elements))

    def build(where: Any) -> Any:
        statement = sa.select(*(element for element, _ in elements)).select_from(picked[0][1])
        for (role, source, _model), join, (prev_role, prev, _m) in zip(
            picked[1:], joins, picked, strict=False
        ):
            statement = statement.join(
                source,
                _on(prev_role, prev, role, source),
                isouter=join != "inner",
                full=join == "full",
            )
        if where is not None:
            role, source, _model = picked[where[0]]
            statement = statement.where(_col(source, "id") > where[1])
        return statement

    def a_where() -> Any:
        if not draw(st.booleans()):
            return None
        return (draw(st.integers(0, len(picked) - 1)), draw(st.sampled_from([1, 2, 10, 11, 100])))

    statement = build(a_where())
    if draw(st.booleans()):
        statement = statement.distinct()
    compound = draw(st.integers(0, 4)) == 0
    if compound:
        statement = statement.union_all(build(a_where()))

    width = len(statement.selected_columns) + sum(
        isinstance(element, TextClause) for element, _ in elements
    )
    limit = draw(st.none() | st.integers(0, 5))
    if limit is not None:
        # Every output column, by position: the order is total up to equal rows.
        statement = statement.order_by(*(sa.literal_column(str(i + 1)) for i in range(width)))
        statement = statement.limit(limit)

    slots = [slot for _, slot in elements]
    if compound:
        slots = [("column",)] * width
    # A bare `text()` is keyed by its text, where Core takes the driver's name for
    # it (`?column?` on postgres): a documented difference (`result.keys_for`).
    has_text = any(isinstance(element, TextClause) for element, _ in elements)
    return {"statement": statement, "slots": slots, "ordered": limit is not None,
            "keys": not has_text}


def _flatten(row: Any, slots: list[tuple[Any, ...]]) -> list[Any]:
    """A rowform row as Core's flat columns, checking each slot's shape on the way."""
    values = (row,) if len(slots) == 1 else tuple(row)
    assert len(values) == len(slots), f"{len(values)} slots, expected {slots}"
    flat: list[Any] = []
    for value, slot in zip(values, slots, strict=True):
        if slot[0] == "model":
            _, model, width = slot
            if value is None:
                flat += [None] * width
                continue
            assert type(value) is model, f"{value!r} is not a {model.__name__}"
            fields = [getattr(value, column.key) for column in model.__table__.columns]
            # All-NULL is "no match", which hydrates to None, not an empty object.
            assert any(field is not None for field in fields), f"an empty {value!r}"
            flat += fields
        elif slot[0] == "columns":
            flat.append(value)  # one column of an undeclared source, filled below
        else:
            flat.append(value)
    return flat


def _expand(slots: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """An undeclared source selected whole is that many column slots."""
    out: list[tuple[Any, ...]] = []
    for slot in slots:
        out += [("column",)] * slot[1] if slot[0] == "columns" else [slot]
    return out


def _same(ours: list[list[Any]], theirs: list[list[Any]], ordered: bool) -> None:
    if not ordered:
        ours, theirs = sorted(ours, key=repr), sorted(theirs, key=repr)
    assert len(ours) == len(theirs), f"{len(ours)} rows, Core has {len(theirs)}"
    for mine, core in zip(ours, theirs, strict=True):
        assert mine == core, f"{mine!r} != {core!r}"
        for a, b in zip(mine, core, strict=True):
            assert type(a) is type(b), f"{a!r} is a {type(a)}, Core's {b!r} a {type(b)}"


async def _run(url: str, case: dict[str, Any]) -> dict[str, Any]:
    statement = case["statement"]
    async with engine_at(url) as db:
        async with db.sa_engine.connect() as conn:
            core = [list(row) for row in await conn.execute(statement)]
            keys = list((await conn.execute(statement)).keys())
        fetched = await db.fetch_all(statement)
        result = await db.execute(statement)
        executed, executed_keys = result.all(), list(result.keys())
        streamed = [row async for row in db.fetch_iter(statement, chunk=2)]
    return {
        "core": core,
        "keys": keys,
        "fetched": fetched,
        "executed": executed,
        "executed_keys": executed_keys,
        "streamed": streamed,
    }


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request):
    if request.param == "sqlite":
        url = sqlite_url(request.getfixturevalue("sqlite_path"))
    else:
        url = pg_url(request.getfixturevalue("pg_dsn"), request.param)

    async def seed():
        async with seeded(url):
            pass

    asyncio.run(seed())
    return url


@settings(
    max_examples=examples(100),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(case=statements())
def test_a_read_matches_core(url, case):
    """Reads only: the fixture seeds once, and every example sees the same rows."""
    out = asyncio.run(_run(url, case))
    slots = _expand(case["slots"])
    for name in ("fetched", "streamed"):
        rows = [_flatten(row, slots) for row in out[name]]
        _same(rows, out["core"], case["ordered"])
    # `execute()`'s rows are always rows, even of one entity.
    rows = [_flatten(tuple(row) if len(slots) > 1 else row[0], slots) for row in out["executed"]]
    _same(rows, out["core"], case["ordered"])
    if case["keys"] and all(slot[0] == "column" for slot in slots):
        assert out["executed_keys"] == out["keys"]
