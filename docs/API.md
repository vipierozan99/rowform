# API reference

Everything in `rf.__all__`. `rf` is `import rowform as rf` throughout.
[GUIDE.md](GUIDE.md) has the recipes; [BENCHMARKS.md](BENCHMARKS.md) the numbers.

## Declaring

### `rf.Base`

Subclass it to make your own base, which carries the `MetaData` that
`create_all()` and Alembic point at. A subclass **with** `__tablename__` builds an
`sa.Table` and a dataclass; one **without** is a mixin whose `Mapped[]` fields
become columns on everything below it, inherited-first. Class keywords
(`frozen=`, `kw_only=`, `slots=`) reach `dataclasses.dataclass`. A row read from the
database is built without calling `__init__`: every selected field is set as the
dataclass's own `__init__` would set it, so `__post_init__` does not run and an
`init=False` field is filled too.

```python
class Base(rf.Base):
    metadata = sa.MetaData()
    type_annotation_map = {str: sa.Text()}      # optional, per-base type overrides
```

Every concrete model has `__table__`, `__tablename__` and `__column_order__`
(set it in the class body to pin physical column order). `metadata`, `registry`,
`type_annotation_map`, `__table__`, `__tablename__` are reserved field names.

Setting `__table__` in the class body instead declares a model over rows something
else defines: an [`rf.view()`](#rfviewname-metadata-select--schemanone---rfview),
a subquery or a CTE. No table is built; each field maps to the selectable's column
keyed by the field name (or, renamed with a leading `mapped_column()` string or
`name=`, the column of that SQL name), whose type it takes, so annotations such as `Mapped[None]` or `Mapped[Literal["x"]]` are fine.
Every column must be declared, in any order — `select(Model)` returns all of them —
and `mapped_column()` may only rename or set `default`/`default_factory`/`init`.

### `rf.mapped_column(*args, default=..., default_factory=..., init=True, **kwargs) -> Any`

`default`, `default_factory` and `init` configure the dataclass field; everything
else goes to `sa.Column`. A leading string (or `name=`) renames the column in SQL;
its key stays the field name, as in SQLAlchemy, so `Table.c.slug`,
`insert().values(dataclasses.asdict(instance))` and `Result` keys all use `slug`.
A `TypeEngine` positional overrides the annotation's type.

Inside the class body the field stands for its column, so `__table_args__` can
name it, as with the ORM. A literal compared in the body is bound before the
annotation is resolved, so give that column its type explicitly (the ORM's rule).

```python
id: Mapped[int] = rf.mapped_column(primary_key=True)
slug: Mapped[str] = rf.mapped_column("url_slug", sa.Text(), unique=True)
org_id: Mapped[int] = rf.mapped_column(sa.ForeignKey("orgs.id"))
status: Mapped[Status] = rf.mapped_column(sa.Enum(Status))
deleted_at: Mapped[datetime | None] = rf.mapped_column()

__table_args__ = (
    sa.UniqueConstraint(slug, org_id),
    sa.CheckConstraint(sa.or_(status != Status.LIVE, deleted_at.is_(None))),
    sa.Index("ix_live_slug", slug, unique=True, postgresql_where=deleted_at.is_(None)),
)
```

### `rf.DEFAULT_TYPE_MAP: dict[type, sa.TypeEngine]`

Used when `Mapped[T]` names no type: `bool`, `int`, `float`, `str`, `bytes`,
`datetime`, `date`, `time`, `timedelta`, `Decimal`, `UUID`, `dict`/`list` (JSON),
any `enum.Enum` subclass, and a `Literal` of strings (a non-native `Enum` of its
values). A base's `type_annotation_map` is consulted first and may map to a type
class or instance. A `NewType` resolves as itself, then as its root supertype, as
SQLAlchemy does. `Mapped[T | None]` makes the column nullable; a union of more
than one non-`None` type needs its column type named, or is a `DeclarationError`.

### `rf.ModelMeta`

The metaclass: `@dataclass_transform` for the checker, and `User.id` returns the
`sa.Column`. A model cannot also inherit `ABC` or `Protocol`
([workaround](GUIDE.md#the-metaclass-conflict)).

### `rf.alias(model, name=None, *, of=None) -> type[Model]`

A second reference to a model's rows, typed as the model. Without `of=`, another
alias of its table; with `of=`, an existing subquery/CTE/alias declared to hold
that model's rows — it must expose exactly the model's columns, in order, or
`DeclarationError` is raised. `name` with `of=` is refused; name the subquery.
`sqlalchemy.orm.aliased()` does not work on a rowform model (no `Mapper`).

### `rf.model_for(from_clause) -> type | None`

The model a `Table`, an alias of one, an `of=` subquery, or a `__table__`
selectable was declared for.

### `rf.view(name, metadata, select, *, schema=None) -> rf.View`

Declares view `name` as `select` on `metadata` and returns it as an `rf.View`, a
`sa.Table` subclass (SQLAlchemy reflects views as tables too) whose columns are the
select's, under the same keys. It is kept out of `metadata.tables`, so
`create_all()` never creates it as a table and Alembic autogenerate neither adds
nor removes it. `create_all(metadata)` creates the views after the tables, in
declaration order, skipping any that exist; `drop_all(metadata)` drops them first,
in reverse, without `CASCADE`. A name is declared once per `MetaData`
(`DeclarationError`). Being a `Table`, statements over it are cached, and
`__table__ = rf.view(...)` type-checks as one.

### `rf.views(metadata) -> dict[str, rf.View]`

The views declared on `metadata`, by name, in declaration order.

### `rf.CreateView(view)` / `rf.DropView(view)`

The DDL `create_all`/`drop_all` emit, for a migration:
`op.execute(rf.CreateView(MyView.__table__))`. The select is rendered with its
literals inlined; `DROP VIEW IF EXISTS`, no `CASCADE`.

## `rf.Engine`

```python
class Engine:
    def __init__(self, engine: AsyncEngine, *, observer: Observer | None = None, around: Around | None = None, verify_cache: bool = False): ...
```

Wraps a SQLAlchemy `AsyncEngine` — never opens, pools or disposes one. Every
statement runs through Core (`AsyncConnection.execute`/`stream`), so Core compiles,
caches, decodes and handles disconnects; rowform plans what the rows mean and
hydrates them. The driver comes from the URL: `aiosqlite`, `asyncpg`, `psycopg`;
anything else, or a sync `Engine`, is a `ConfigurationError`.

On an aiosqlite engine, wrapping registers two listeners **on the engine you
passed**: pool `connect` sets `isolation_level=None`, and engine `begin` sends a
literal `BEGIN`. This is SQLAlchemy's documented pysqlite recipe (without it
`begin_nested()` savepoints silently land outside their transaction), and it
changes transaction behaviour for every user of that `AsyncEngine`, not only
rowform. Given an `engine.execution_options(...)` clone, the listeners go on
the engine it was cloned from, which shares its pool. On every engine, wrapping
also listens to Core's `before_cursor_execute`, `after_cursor_execute` and
`handle_error`, for the observer, `around` and cancellation; they act only on
rowform's own statements.

Attributes: `sa_engine`, `dialect` (the engine's own, `initialize()`d), `driver`,
`observer` and `around` (both reassignable), `cached_statements` (the statement
shapes planned: one per compiled statement in Core's cache, held weakly, so Core's
`query_cache_size` bounds them).

`verify_cache=True` is for a test suite. SQLAlchemy's cache key is structural, and
a statement that hits the cache runs the first statement's SQL and decodes rows
with the first statement's types. A construct with `inherit_cache = True`, or a
type with `cache_ok = True`, that keeps state outside the key therefore gets
another statement's behaviour, silently. With this on, every hit of a shape this
engine has planned is compared with a fresh compile of the statement that hit —
SQL, literal values, the state of each bind and result type, the row shape — and a
difference raises `CacheMismatchError` naming it. It costs one compile per
statement, so leave it off in a service.

It compares all of a type's attributes, so two types that differ only in state
that cannot matter are reported too, and state held inside a SQLAlchemy object
(an expression stored on a type) is not compared.

### One-shot reads

#### `await engine.fetch_all(statement, **params) -> list`

Hydrated rows; `**params` supplies `bindparam()` values. Overloaded on arity: one
selected entity gives `list[T]`, two to four give `list[tuple[...]]` in select
order, more degrades to `list[Any]`. `StatementError` for a statement returning
no rows.

Statements compile as Core compiles them, with the engine's `enable_from_linting`,
so a SELECT with a cartesian product warns as it would through Core.

A one-shot `SELECT` runs on its own pooled connection in a transaction, as Core
runs one, ended by the pool's rollback on return. On sqlite it **runs outside a
transaction**: it checks out from `sa_engine.execution_options(**driver.autocommit)`,
the same engine and pool, where rowform's `BEGIN` listener sends no `BEGIN` (not
SQLAlchemy's `AUTOCOMMIT`, which resets with a `PRAGMA` on checkin). A lone
statement is one snapshot either way; a read that needs a transaction belongs in a
[scope](#scopes). Postgres keeps Core's transaction: SQLAlchemy's asyncpg adapter
prepares and executes in two round trips, which a transaction pooler could send to
different servers ([pgbouncer](GUIDE.md#behind-pgbouncer)), and psycopg discards its
prepared statements on a `ROLLBACK`, so in autocommit one a migration made stale
would fail on every call. A write with `RETURNING` opens a transaction and commits.

#### `await engine.fetch_one(statement, **params) -> T | None`

The first row, shaped as `fetch_all` shapes one; narrowed to `LIMIT 1` when the
statement is a `Select` without its own limit. One selected entity is already
unwrapped, so `fetch_one(sa.select(sa.func.count()).select_from(User))` is an
`int`. Same checkout rules as `fetch_all`.

#### `engine.fetch_iter(statement, *, chunk=1000, **params) -> AsyncIterator`

The same rows through Core's stream (`yield_per=chunk`), `chunk` at a time;
iterate, do not await. Always in a transaction (a server-side cursor needs one).
The connection is held for the whole iteration. `ConfigurationError` for
`chunk < 1`; on psycopg an `INSERT ... RETURNING` fails as Core's does, since
postgres cannot `DECLARE` a cursor for it.

A `CompoundSelect` (`union`, `union_all`) hydrates **scalars**, not models, through
any of the above; use `rf.alias(Model, of=stmt.subquery())`.

### One-shot writes

#### `await engine.execute(statement, parameters=None, **params) -> Result`

The compatibility track's one-shot, in a transaction as Core runs one: a `SELECT`
runs without committing, anything else is committed. `parameters` is a
dict or a list of dicts (executemany), as `AsyncConnection.execute` takes it;
`**params` merges into it. A statement with no result set gives a *closed*
`Result` — `.rowcount` works, `.all()` raises `ResourceClosedError`.

Writes are Core's: defaults, `onupdate=`, compiling per parameter key set and
per executemany, `inserted_primary_key` and `rowcount` (psycopg reports -1 for an
`INSERT` whose key came back by implicit `RETURNING`) are what
`AsyncConnection.execute` gives. A column default that only the database can
compute is a `SELECT` Core runs first; the observer reports it as a statement of
its own.

An `INSERT ... RETURNING` with many sets returns every row, by Core's
"insertmanyvalues": it runs as multi-row statements, a page of sets each
(`insertmanyvalues_page_size`, on `create_async_engine` or as an execution
option; 1000 by default), with
the same SQL and the same rows as Core. Rows come back in parameter order only
with `.returning(..., sort_by_parameter_order=True)`. The observer is called once
per statement sent. An `UPDATE` or `DELETE` with `RETURNING` and many sets is
Core's `sa.exc.StatementError`. `execute_many()` is Core's executemany and returns
its `rowcount`.

#### `await engine.scalar(...)` / `await engine.scalars(...)`

`execute(...).scalar()` / `.scalars()`; the rows are buffered, so the result
outlives the connection.

#### `await engine.execute_many(statement, params: Sequence[dict]) -> Any`

Core's executemany, committed; returns its `rowcount`. Empty `params` is a no-op.
A statement whose SQL is rewritten per set — an expanding `IN`, a literal-execute
bind — is Core's `sa.exc.StatementError`; run those one `execute()` each inside a
scope.

#### `await engine.copy_in(table, rows: Sequence[dict], *, columns=None) -> int`

Bulk-load through COPY, postgres only (`UnsupportedError` elsewhere). Values go
through the same bind processors an INSERT would. `columns` defaults to all;
every row must carry each named one. `EngineStateError` inside a scope — use
`conn.copy_in()`.

### Schema

`await engine.create_all(metadata)` / `await engine.drop_all(metadata, *,
ignore_missing=True)`: SQLAlchemy's schema generator through `run_sync`.
`create_all` is bootstrap (`checkfirst=False`); point Alembic at the same
`MetaData` for anything that already exists.

### Scopes

#### `async with engine.connect(bind=None, **execution_options) as conn:`

`AsyncEngine.connect()`: commit-as-you-go — the first statement autobegins,
leaving without `commit()` rolls back.

`bind=` runs on an `AsyncConnection` or `AsyncSession` somebody else owns:
statements see that transaction's uncommitted writes and roll back with it, and
rowform neither begins nor ends anything. Flush the session first — rowform reads
the connection under it, so a pending `add()` is invisible. A session with
`binds=` hands over its connection to *this* engine (the one `rf.Engine` wraps),
so one session can serve an `rf.Engine` per database; a session bound nowhere to
this engine is a `ConfigurationError`. `execution_options`
with `bind=` and a connection from another driver are both `ConfigurationError`.

#### `async with engine.begin(**execution_options) as conn:`

`AsyncEngine.begin()`: commits on clean exit, rolls back on any exception.
`execution_options` reach `AsyncConnection.execution_options()` —
`isolation_level="SERIALIZABLE"`, `postgresql_readonly=True`.

#### `schema_translate_map`

Honoured as Core honours it, from the execution options in force: the wrapped
engine's (`create_async_engine(url, execution_options={...})`), a scope's
(`engine.begin(schema_translate_map={...})`, or the connection or session passed
to `bind=`), or the statement's own. Where more than one carries a map, Core's
order decides: the scope's, then the engine's, then the statement's. Core compiles
a statement once for all maps and fills the schema in per execution, so a tenant
per request is not a compile per request.

`copy_in` follows the same map, on the engine and inside a scope.

A `CoreQuery` from `engine.prepare()` runs as the statement it was compiled from,
so it is translated wherever it runs, as the statement would be.

Inside either scope, `engine.fetch_*`, `engine.execute*` and `engine.copy_in`
raise `EngineStateError`: they would take a different pooled connection. The
guard is a `ContextVar`, so a task started with `asyncio.create_task` inside the
block inherits it and gets the same error.

#### `async with engine.acquire() as driver_conn:`

The raw driver connection, for anything the engine does not model. Nothing is
committed.

### Disconnects

Core's: a driver exception that `dialect.is_disconnect` recognises invalidates the
pooled connection, so the next borrower gets a fresh one. rowform asks the dialect
the same way for a COPY, which runs on the driver connection. Bound scopes
(`bind=`) are never invalidated by rowform — the connection is the caller's.

### After a migration

Statements are prepared where Core prepares them: on asyncpg in SQLAlchemy's
per-connection adapter cache, so `prepared_statement_cache_size` and
`prepared_statement_name_func` apply; on psycopg by psycopg, after
`prepare_threshold` runs. When postgres refuses one prepared before the schema
changed (`cached plan must not change result type`; `cache lookup failed for type`
after an enum is recreated), the error is Core's, raised once
(`sa.exc.NotSupportedError`, `sa.exc.InternalError`) while SQLAlchemy's asyncpg
adapter invalidates its caches; psycopg prepares again without raising. Nothing is
retried. Values decode through Core's result processors, so a warm statement keeps
the old type's processor as Core's does. Which migrations are safe for code still
running: [GUIDE](GUIDE.md#migrating-under-live-traffic).

### Errors

A driver error is SQLAlchemy's, raised by Core, or for a COPY or a pipeline as Core
would raise it: the matching `sa.exc.DBAPIError` subclass (`IntegrityError`,
`OperationalError`, ...) with `.statement`, `.params` and `.orig`. Code that catches `asyncpg.UniqueViolationError` or `psycopg.errors.*`
directly must catch the SQLAlchemy class instead, or read `.orig` (asyncpg's own
exception is `.orig.__cause__`). Inside a pipeline the error has no `.statement`.

### `engine.prepare(statement) -> CoreQuery`

The statement compiled for this engine's dialect, typed by the rows it hydrates
into: `.sql`, `.entities`, `.returns_rows`, `.is_select`, `.statement`. It runs as
the statement itself would, through Core's cache, so preparing is convenience, not
speed. A prepared statement that SQLAlchemy cannot cache does not warn (see
`UncacheableStatementWarning`).

`.sql` is compiled when `prepare()` is called, which on an engine that has never
connected uses SQLAlchemy's defaults for the server; what runs is compiled by Core
when it runs.

## `rf.Connection`

Yielded by `connect()` and `begin()`. Two tracks, told apart by name.

**Compatibility track** — SQLAlchemy's `Result` over rowform's hydrated rows, so
every accessor is the upstream implementation:

| | |
|---|---|
| `await conn.execute(stmt, parameters=None, **params)` | `Result`, with Core's `rowcount` (-1 where the driver reports none, as for a sqlite SELECT); a list of dicts is an executemany |
| `await conn.scalar(stmt, ...)` / `await conn.scalars(stmt, ...)` | as `AsyncConnection` |
| `await conn.stream(stmt, *, chunk=1000, ...)` / `stream_scalars(...)` | `AsyncResult` / `AsyncScalarResult` over a server cursor; `chunk` is its `yield_per`, which sizes `partitions()` and `fetchmany()` given none |
| `await conn.exec_driver_sql(sql, parameters=None)` | a literal string, through Core's `exec_driver_sql` |
| `conn.begin()` / `conn.begin_nested()` | SQLAlchemy's `AsyncTransaction`, unwrapped |
| `await conn.commit()` / `rollback()` / `close()` | `EngineStateError` on a `bind=` scope |
| `await conn.execution_options(**opts)` | |
| `conn.in_transaction()` / `in_nested_transaction()` / `closed` | |

**Hot track** — hydrated objects, no `Result`, no `Row`:

| | |
|---|---|
| `await conn.fetch_all(stmt, **params)` | `list[T]`, arity-overloaded as on `Engine` |
| `await conn.fetch_one(stmt, **params)` | `T \| None` |
| `conn.fetch_iter(stmt, *, chunk=1000, **params)` | `AsyncIterator[T]` |
| `await conn.execute_many(stmt, params)` | Core's `rowcount` |
| `await conn.copy_in(table, rows, *, columns=None)` | postgres only |
| `conn.pipeline()` | psycopg only: statements go out without waiting; errors arrive at the block's end. A statement that returns rows is `UnsupportedError` inside one: Core reads a result as it executes, and a pipelined statement has none yet |
| `conn.connection` / `conn.sa_connection` | the driver connection, and SQLAlchemy's |

The tracks differ in one place: for a single selected entity `execute().all()`
gives `[Row(User,)]` and `fetch_all()` gives `[User]`. At two or more they agree.

`Result.keys()` are Core's: the compiler's names for the selected columns, so a
repeated `id` is `id`, `id_1`, an unnamed expression `anon_1`, `func.count()`
`count_1`, a bare `text()` column the driver's (`?column?` on postgres). A whole
model is keyed by its class name, and a column beside it keeps its own name even
where Core's would be suffixed against the model's columns. A NULL in a single
selected column is a row like any other: `one()` gives `(None,)`, `scalar_one()`
gives `None`.

### `rf.active_connection() -> Connection | None`

The innermost scope open in this task (bound scopes included).

## `rf.Observer`

```python
Observer = Callable[[str, float, int | None, CacheStats | None], None]
```

Called after every statement Core sends for a rowform call, from its cursor events,
with the SQL, the cursor's execute in seconds, the row count (`None` when none are
returned, or when one call sent several statements; for `fetch_iter`, once with the
total), and what Core's statement cache did: `context.cache_hit`, a
`sqlalchemy.engine.interfaces.CacheStats` — `CACHE_HIT`, `CACHE_MISS`, or
`NO_CACHE_KEY` for a statement compiled on every call. It is `None` for a COPY.
Exceptions propagate. `logging.getLogger("rowform")` logs each hydrator build (with
source) at DEBUG; Core's own `echo` logs the SQL.

## `rf.Around`

```python
Around = Callable[[str], AbstractContextManager[Any]]
```

Called with the SQL (for `copy_in`, `COPY table (columns)`) of every statement Core
sends for a rowform call. The context manager is entered as the cursor executes and
exited when it returns or raises, seeing the exception as Core raises it. A stream
is one statement, so one span: fetching its later chunks is not inside it, and it is
never held across a `yield`, so a contextvar-based span (OpenTelemetry) is not left
current while the consumer's code runs. Rows are hydrated outside it.

## Errors

All inherit `RowformError` and the builtin they replaced.

| | also a | raised when |
|---|---|---|
| `DeclarationError` | `TypeError` | a model cannot become a table; `alias(of=)` columns mismatch — at class creation |
| `ConfigurationError` | `TypeError`, `ValueError` | an engine or scope option it cannot honour |
| `UnsupportedError` | `NotImplementedError` | the driver has no such capability |
| `StatementError` | `ValueError` | right statement, wrong method |
| `PlanError` | `ValueError` | the result's shape and the plan disagree |
| `EngineStateError` | `RuntimeError` | an engine one-shot inside a scope; ending a `bind=` transaction |
| `CacheMismatchError` | `RuntimeError` | under `verify_cache=True`, a cache hit that is not what the statement compiles to |

### `rf.UncacheableStatementWarning`

A `UserWarning`, raised at the line that ran a statement SQLAlchemy gave no cache
key: it is compiled, and its hydrator built, on every call. The usual causes are
`inherit_cache = False` on a construct and a column type without `cache_ok = True`;
SQLAlchemy itself stays silent once either is set to `False`. To fail a test suite
on one:

```python
warnings.filterwarnings("error", category=rf.UncacheableStatementWarning)
```

A statement meant to compile per call (a multi-row `VALUES`) says so by being
prepared at the call, `await db.execute(db.prepare(stmt))`, which does not warn.

Driver errors are not `RowformError`s: they are `sa.exc.DBAPIError` subclasses, as in
SQLAlchemy (see [Disconnects](#disconnects) and the Errors note below it).

## Lower level

| | |
|---|---|
| `rf.CoreQuery` | one statement compiled for one dialect: `.statement`, `.sql`, `.returns_rows`, `.is_select`, `.entities`; it runs as `.statement` |
| `rf.plan(statement, compiled=None) -> Plan` | what the rows mean, from the statement compiled for its dialect when given (without it the FROM list is found by a dialect-less compile, which refuses what only a dialect renders): a from clause selected whole is a model, anything else a scalar (a bare `text()` included); a hand-listed full column list stays scalars. `Plan.wrap` is true at two or more entities |
| `rf.compile_hydrator(plan, width)` | the generated `rows -> list` function over rows Core has decoded; source on `__source__`; `PlanError` if `width` is not the plan's column count |
| `rf.Driver` / `rf.driver_for(dialect)` | what differs per driver once Core runs every statement: `configure` (the sqlite recipe), `autocommit` (a one-shot read's execution options; sqlite only), `on_cancelled` (interrupting sqlite), `copy_in`, `pipeline`, and `errors`/`translate` for SQLAlchemy-compatible errors from those two; each takes `native(dbapi_connection)`, the driver connection (on asyncpg, SQLAlchemy's adapter around it) |
| `rf.__version__` | single-sourced into the package metadata |
