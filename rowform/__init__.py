"""rowform: SQLAlchemy Core statements and schema, typed dataclass rows, no ORM session.

    import sqlalchemy as sa
    from sqlalchemy.orm import Mapped
    import rowform as rf

    class User(rf.Base):
        __tablename__ = "users"
        id: Mapped[int] = rf.mapped_column(primary_key=True)
        name: Mapped[str]

    db = rf.Engine(create_async_engine("postgresql+asyncpg://localhost/app"))
    users = await db.fetch_all(sa.select(User).where(User.name == "ada"))  # list[User]

`fetch_*` returns hydrated objects; `execute()` returns SQLAlchemy's own `Result`.
`db.begin()`/`db.connect()` are `AsyncEngine`'s, yielding an `rf.Connection`;
`rf.Connection(db, conn)` reads on an `AsyncConnection` you opened, inside its transaction.
"""

from .compile import compile_hydrator
from .connection import Connection
from .engine import Engine, Observer
from .errors import (
    ConfigurationError,
    DeclarationError,
    PlanError,
    RowformError,
    StatementError,
    UncacheableStatementWarning,
    UnsupportedError,
)
from .model import DEFAULT_TYPE_MAP, Base, ModelMeta, alias, mapped_column, model_for
from .planner import Plan, plan
from .query import CoreQuery
from .row import row
from .view import CreateView, DropView, View, view, views

#: Read by [tool.hatch.version] in pyproject.toml.
__version__ = "0.1.0"

__all__ = [
    "DEFAULT_TYPE_MAP",
    "Base",
    "ConfigurationError",
    "Connection",
    "CoreQuery",
    "CreateView",
    "DeclarationError",
    "DropView",
    "Engine",
    "ModelMeta",
    "Observer",
    "Plan",
    "PlanError",
    "RowformError",
    "StatementError",
    "UncacheableStatementWarning",
    "UnsupportedError",
    "View",
    "__version__",
    "alias",
    "compile_hydrator",
    "mapped_column",
    "model_for",
    "plan",
    "row",
    "view",
    "views",
]
