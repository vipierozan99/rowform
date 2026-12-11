"""What differs between drivers once SQLAlchemy owns the pool, the transaction and
every statement: the sqlite setup SQLAlchemy documents, interrupting a cancelled
sqlite statement, COPY, and psycopg's pipeline mode.

Nothing here opens a connection; each method takes `native()` of the connection
SQLAlchemy checked out, and the dialect is the wrapping engine's own.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Sequence
from functools import cached_property
from typing import Any

import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.util import await_only

from .errors import ConfigurationError, UnsupportedError


class Driver(ABC):
    """One driver's primitives; `driver_for()` picks one from the dialect."""

    #: The execution options that run a one-shot SELECT outside a transaction; none
    #: on postgres, where Core's transaction stays. SQLAlchemy's asyncpg adapter
    #: prepares and executes in two round trips, which a transaction pooler can send
    #: to different servers, and psycopg drops its prepared statements only on a
    #: ROLLBACK, so in autocommit one whose result type a migration changed fails on
    #: every call until the connection is replaced.
    autocommit: dict[str, Any] = {}  # noqa: RUF012

    #: True when the driver connection is still outside a transaction SQLAlchemy has
    #: opened, and needs `enter_transaction()` before COPY (asyncpg only).
    defers_transaction = False

    def __init__(self, dialect: Any):
        self.dialect = dialect

    def native(self, dbapi_connection: Any) -> Any:
        """What this driver's methods take, given SQLAlchemy's adapted DBAPI connection:
        the driver connection under it, except where the adapter is needed (asyncpg).
        """
        return dbapi_connection.driver_connection

    async def enter_transaction(self, sa_conn: Any) -> None:
        """Put the driver connection inside the transaction SQLAlchemy opened on
        `sa_conn`. Default: nothing — it already is, except on asyncpg.
        """

    def configure(self, engine: Any) -> None:
        """Per-driver setup on the `AsyncEngine` being wrapped. Default: none."""

    def on_cancelled(self, dbapi_connection: Any, cursor: Any) -> None:
        """Called in Core's greenlet, from its error hook, when a rowform statement is
        cancelled and before Core invalidates the connection; `cursor` is the DBAPI
        cursor, if any. Default: nothing; postgres cancels server-side.
        """

    @cached_property
    def errors(self) -> tuple[type[Exception], ...]:
        """What `copy_in` and a pipeline raise for a server or connection error;
        `translate()` turns each into the DBAPI exception SQLAlchemy's adapter would
        have raised.
        """
        return (self.dialect.loaded_dbapi.Error,)

    def translate(self, err: Exception) -> Exception:
        """The DBAPI exception SQLAlchemy's own adapter would have raised for `err`.
        Default: `err` itself — aiosqlite and psycopg already raise DBAPI errors.
        """
        return err

    async def copy_in(
        self,
        conn: Any,
        table: sa.Table,
        schema: str | None,
        columns: Sequence[str],
        records: Sequence[tuple],
    ) -> int:
        """Per-driver COPY into `schema`, which is the table's own after any
        `schema_translate_map`. Default: refused; only postgres has one."""
        raise UnsupportedError(
            f"{self.dialect.driver} has no COPY path — that is a postgres feature. "
            f"Use execute_many() instead."
        )

    def pipeline(self, conn: Any) -> Any:
        """Per-driver pipeline mode. Default: refused; only psycopg has one."""
        raise UnsupportedError(
            f"{self.dialect.driver} has no pipeline mode. psycopg3 is the only "
            f"driver here that implements one; asyncpg has no such API, and "
            f"sqlite is a local file with no round trip to hide."
        )


class SqliteDriver(Driver):
    """aiosqlite."""

    # Not SQLAlchemy's AUTOCOMMIT: resetting it on checkin costs a PRAGMA and undoes
    # `configure()`'s `isolation_level = None`, under which sqlite already runs a
    # statement outside a transaction unless `BEGIN` is sent.
    autocommit = {"rowform_no_begin": True}  # noqa: RUF012

    def configure(self, engine: Any) -> None:
        """SQLAlchemy's documented pysqlite recipe: `isolation_level=None` and an explicit
        `BEGIN` on the `begin` event. Without it `begin_nested()`'s savepoint lands
        outside the transaction (pysqlite begins before DML, not before SAVEPOINT) and
        silently survives the outer rollback.
        """
        sync = engine.sync_engine
        # An `execution_options()` clone shares its parent's pool and fires its
        # parent's listeners with its own, so the listeners go on the root
        # (`_proxied`, SQLAlchemy-private): on both, `BEGIN` would be sent twice.
        while (parent := getattr(sync, "_proxied", None)) is not None:
            sync = parent
        if getattr(sync, "_rowform_sqlite_configured", False):
            return
        sync._rowform_sqlite_configured = True

        @event.listens_for(sync, "connect")
        def _no_implicit_begin(dbapi_connection: Any, _record: Any) -> None:
            dbapi_connection.isolation_level = None

        @event.listens_for(sync, "begin")
        def _explicit_begin(conn: Any) -> None:
            if conn.get_execution_options().get("rowform_no_begin"):
                return
            # Driver connection: one worker-thread hop, not the cursor adapter's three.
            # `await_only` is safe: rowform is async-only, so this runs in a greenlet.
            await_only(conn.connection.driver_connection.execute("BEGIN"))

    def on_cancelled(self, dbapi_connection: Any, cursor: Any) -> None:
        """`interrupt()` the statement still running in aiosqlite's worker thread:
        closing the connection, which Core does next, would queue behind it. Then
        close the cursor: sqlite keeps a server-side cursor's lock past the
        connection's close until its statement is finalized.
        """
        await_only(dbapi_connection.driver_connection.interrupt())
        if cursor is not None:
            cursor.close()


class AsyncpgDriver(Driver):
    """asyncpg. JSON codecs are registered by SQLAlchemy's dialect `on_connect`."""

    defers_transaction = True

    def native(self, dbapi_connection):
        return dbapi_connection

    async def enter_transaction(self, sa_conn):
        """Start the asyncpg transaction SQLAlchemy's `begin()` only promised.

        SQLAlchemy's adapter starts it lazily on the first statement through its own
        cursor, and COPY does not go through one — so without this a COPY that opens
        a scope would not be inside it.
        Driving the adapter's private `_transaction`/`_start_transaction` keeps its
        `commit()`/`rollback()` in charge of ending it.
        """
        adapted = sa_conn.sync_connection.connection.dbapi_connection
        if adapted._transaction is None:
            await adapted._start_transaction()

    @cached_property
    def errors(self):
        return tuple(self.dialect.loaded_dbapi._asyncpg_error_translate)

    def translate(self, err):
        """SQLAlchemy's asyncpg adapter keeps this map; asyncpg's own errors are not DBAPI
        ones. Every class in `errors` is a key, so the walk always finds one.
        """
        mapping = self.dialect.loaded_dbapi._asyncpg_error_translate
        for cls in type(err).__mro__:
            if cls in mapping:
                translated = mapping[cls](f"{type(err)}: {err}")
                translated.pgcode = translated.sqlstate = getattr(err, "sqlstate", None)
                translated.__cause__ = err
                return translated
        raise AssertionError(f"{type(err)} is not in the asyncpg error map") from err

    async def copy_in(self, conn, table, schema, columns, records):
        """asyncpg's binary COPY; it encodes values with the same codecs a query would."""
        # `schema=None` stays unqualified so `search_path` resolves it, as psycopg's does.
        await conn.driver_connection.copy_records_to_table(
            table.name,
            records=records,
            columns=list(columns),
            schema_name=schema,
        )
        return len(records)


class PsycopgDriver(Driver):
    """psycopg3."""

    async def copy_in(self, conn, table, schema, columns, records):
        """`COPY ... FROM STDIN`; identifiers quoted by SQLAlchemy's own preparer."""
        preparer = self.dialect.identifier_preparer
        target = preparer.format_table(table, use_schema=False)
        if schema is not None:
            target = f"{preparer.quote_schema(schema)}.{target}"
        names = ", ".join(preparer.quote(name) for name in columns)
        async with conn.cursor() as cursor, cursor.copy(f"COPY {target} ({names}) FROM STDIN") as copy:
            for record in records:
                await copy.write_row(record)
        return len(records)

    def pipeline(self, conn: Any) -> Any:
        """psycopg's pipeline mode; needs libpq 14+, so it is checked rather than assumed."""
        import psycopg

        supported = getattr(getattr(psycopg, "capabilities", None), "has_pipeline", None)
        available = supported() if supported is not None else psycopg.Pipeline.is_supported()
        if not available:
            raise UnsupportedError(
                "this psycopg build has no pipeline mode; it needs libpq 14 or newer"
            )
        return conn.pipeline()


#: Keyed by `dialect.driver`, the name after the `+` in the URL.
DRIVERS: dict[str, type[Driver]] = {
    "aiosqlite": SqliteDriver,
    "asyncpg": AsyncpgDriver,
    "psycopg": PsycopgDriver,
}


def driver_for(dialect: Any) -> Driver:
    """The primitives for the dialect. Refuses a sync driver: rowform awaits
    SQLAlchemy's async connection, so there has to be one.
    """
    try:
        return DRIVERS[dialect.driver](dialect)
    except KeyError:
        raise ConfigurationError(
            f"no rowform driver for {dialect.name}+{dialect.driver}; "
            f"supported: {', '.join(sorted(DRIVERS))}. The engine must be an async "
            f"one (create_async_engine, not create_engine)."
        ) from None
