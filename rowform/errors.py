"""Every error rowform raises deliberately, under one catchable base.

Each class also inherits the builtin it replaces (`TypeError`, `ValueError`,
`RuntimeError`), so existing `except` clauses keep working. Driver errors are
raised as SQLAlchemy's own `sa.exc.DBAPIError` subclasses, as `Connection` would.
"""

from __future__ import annotations


class RowformError(Exception):
    """Base for every error rowform raises on purpose."""


class DeclarationError(RowformError, TypeError):
    """A model declaration cannot become a table, or `alias(of=...)` was given a
    from clause whose columns are not exactly the model's. Raised at import time.
    """


class ConfigurationError(RowformError, TypeError, ValueError):
    """An engine, scope or statement was given an option it cannot honour."""


class UnsupportedError(RowformError, NotImplementedError):
    """The backend has no way to express what was asked (COPY, pipeline, isolation)."""


class StatementError(RowformError, ValueError):
    """The statement is wrong for the method: `fetch_all()` of something returning
    no rows would answer `[]` and read as "nothing matched".
    """


class PlanError(RowformError, ValueError):
    """rowform cannot say what this statement's rows mean, or the driver's column count disagrees."""


class CacheMismatchError(RowformError, RuntimeError):
    """Under `Engine(verify_cache=True)`: a statement hit the cache, and the entry
    is not what the statement compiles to on its own.
    """


class UncacheableStatementWarning(UserWarning):
    """SQLAlchemy gave this statement no cache key, so it is compiled, and its
    hydrator built, on every call. A warning and not an error because some
    statements are meant to be (a multi-row `VALUES`): `engine.prepare()` one at
    the call to say so, or turn the rest into errors with a warnings filter.
    """


class EngineStateError(RowformError, RuntimeError):
    """`db.fetch_all()` inside `db.connect()`/`begin()`, where it would miss the scope's state."""
