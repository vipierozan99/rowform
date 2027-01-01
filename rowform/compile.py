"""Per-statement code generation: Core's rows -> model instances.

One function is generated per statement shape so each field store is a plain
`STORE_ATTR` against a fixed name, which CPython's specialising interpreter
quickens; `setattr`/descriptor calls defeat that. The source is kept on the
function as `__source__`.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

from .errors import PlanError
from .planner import Entity, Plan

_LOG = logging.getLogger("rowform")


def compile_hydrator(plan: Plan, width: int) -> Any:
    """Build a `rows -> list` function for one planned statement, over rows of
    `width` columns already decoded by Core.
    """
    if width != len(plan.columns):
        raise PlanError(
            f"the statement plans {len(plan.columns)} columns but the result has "
            f"{width}; refusing to hydrate rather than mis-assign fields"
        )

    namespace: dict[str, Any] = {"_new": object.__new__, "_set": object.__setattr__}
    field_vars = [f"f{i}" for i in range(len(plan.columns))]

    lines = [
        "def _hydrate(rows):",
        "    out = []",
        "    append = out.append",
        # The trailing comma is load-bearing: `for f0, in rows` unpacks a 1-tuple.
        f"    for {', '.join(field_vars)}, in rows:",
    ]

    offset = 0
    positions = itertools.count()

    def slot(entity: Entity) -> str:
        """Emit what `entity` needs and return the expression for its value."""
        nonlocal offset
        if entity[0] == "column":
            offset += 1
            return field_vars[offset - 1]

        position = next(positions)
        if entity[0] == "row":
            namespace[f"_c{position}"] = entity[1]
            return f"_c{position}({', '.join([slot(argument) for argument in entity[2]])})"

        _, model_cls, pairs, nullable = entity
        target = f"o{position}"
        namespace[f"_c{position}"] = model_cls
        mine = field_vars[offset : offset + len(pairs)]
        # A frozen dataclass refuses attribute stores; its own `__init__` goes
        # through `object.__setattr__`, and so does this.
        frozen = model_cls.__dataclass_params__.frozen

        indent = "        "
        if nullable:
            # Reached through an OUTER join: a NULL key means "no match" -> None, as in
            # the ORM. Not every column: Core has decoded them, and a type may decode
            # NULL to a value. A model with no key falls back to all of its columns.
            key = [var for var, (_, column) in zip(mine, pairs) if column.primary_key]
            lines.append(f"{indent}if {' is None and '.join(key or mine)} is None:")
            lines.append(f"{indent}    {target} = None")
            lines.append(f"{indent}else:")
            indent += "    "

        lines.append(f"{indent}{target} = _new(_c{position})")
        for attr, _ in pairs:
            if frozen:
                lines.append(f"{indent}_set({target}, {attr!r}, {field_vars[offset]})")
            else:
                lines.append(f"{indent}{target}.{attr} = {field_vars[offset]}")
            offset += 1
        return target

    slots = [slot(entity) for entity in plan.entities]
    if plan.wrap:
        lines.append(f"        append(({', '.join(slots)},))")
    else:
        lines.append(f"        append({slots[0]})")
    lines.append("    return out")

    source = "\n".join(lines)
    exec(source, namespace)  # noqa: S102 -- our own generated source, not external input
    hydrate = namespace["_hydrate"]
    hydrate.__source__ = source
    _LOG.debug("hydrator built:\n%s", source)
    return hydrate
