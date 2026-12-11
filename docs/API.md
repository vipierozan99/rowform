# API reference

Everything in `rf.__all__`. `rf` is `import rowform as rf` throughout.
[GUIDE.md](GUIDE.md) has the recipes; [BENCHMARKS.md](BENCHMARKS.md) the numbers.

## Declaring

### `rf.Base`

Subclass it to make your own base, which carries the `MetaData` that
`create_all()` and Alembic point at. A subclass **with** `__tablename__` builds an
`sa.Table` and a dataclass; one **without** is a mixin whose `Mapped[]` fields
become columns on everything below it, inherited-first. Class keywords
(`frozen=`, `kw_only=`, `slots=`) reach `dataclasses.dataclass`.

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
    def __init__(self, engine: AsyncEngine, *, observer: Observer | None = None, around: Around | None = None, cache_size: int | None = 500, verify_cache: bool = False): ...
```

Wraps a SQLAlchemy `AsyncEngine` — never opens, pools or disposes one. The driver
comes from the URL: `aiosqlite`, `asyncpg`, `psycopg`; anything else, or a sync
`Engine`, is a `ConfigurationError`.

On an aiosqlite engine, wrapping registers two listeners **on the engine you
passed**: pool `connect` sets `isolation_level=None`, and engine `begin` sends a
literal `BEGIN`. This is SQLAlchemy's documented pysqlite recipe (without it
`begin_nested()` savepoints silently land outside their transaction), and it
changes transaction behaviour for every user of that `AsyncEngine`, not only
rowform. Given an `engine.execution_options(...)` clone, the listeners go on
the engine it was cloned from, which shares its pool.

Attributes: `sa_engine`, `dialect` (the engine's own, `initialize()`d), `driver`,
`observer` and `around` (both reassignable), `cached_statements`.

`verify_cache=True` is for a test suite. SQLAlchemy's cache key is structural, and
a statement that hits the cache runs the first statement's SQL and decodes rows
with the first statement's types. A construct with `inherit_cache = True`, or a
type with `cache_ok = True`, that keeps state outside the key therefore gets
another statement's behaviour, silently. With this on, every hit is compared with
a fresh compile of the statement that hit — SQL, literal values, the state of each
bind and result type, the row shape — and a difference raises `CacheMismatchError`
naming it. It costs one compile per statement, so leave it off in a service.

It compares all of a type's attributes, so two types that differ only in state
that cannot matter are reported too, and state held inside a SQLAlchemy object
(an expression stored on a type) is not compared.

### One-shot reads

#### `await engine.fetch_all(statement, **params) -> list`

Hydrated rows; `**params` supplies `bindparam()` values. Overloaded on arity: one
selected entity gives `list[T]`, two to four give `list[tuple[...]]` in select
order, more degrades to `list[Any]`. `StatementError` for a statement returning
no rows.

Statements compile with the engine's `enable_from_linting` (on by default, as in
`create_async_engine`), so a SELECT with a cartesian product warns as it would
through Core, once per compiled shape.

A one-shot `SELECT` **checks out from the pool directly and runs outside any
transaction**: no `Connection`/`AsyncConnection` is built, no `BEGIN` is sent,
and on psycopg the driver's `autocommit` is flipped on for the statement. On
asyncpg a statement not yet prepared on that connection is prepared and run inside
a `BEGIN`/`COMMIT`, as Core runs every statement: behind a transaction pooler the
two would otherwise reach different servers ([pgbouncer](GUIDE.md#behind-pgbouncer)). No
isolation level applies to such a read — a lone statement is one snapshot — so a
read that needs one belongs in a [scope](#scopes). The direct checkout is skipped,
per call and silently, whenever anything listens on the engine's `engine_connect`
event: `engine.execution_options(isolation_level=...)` registers one,
`create_async_engine(url, isolation_level=...)` does not. A write with
`RETURNING` opens a transaction and commits.

#### `await engine.fetch_one(statement, **params) -> T | None`

The first row, shaped as `fetch_all` shapes one; narrowed to `LIMIT 1` when the
statement is a `Select` without its own limit. One selected entity is already
unwrapped, so `fetch_one(sa.select(sa.func.count()).select_from(User))` is an
`int`. Same checkout rules as `fetch_all`.

#### `engine.fetch_iter(statement, *, chunk=1000, **params) -> AsyncIterator`

The same rows through a cursor, `chunk` at a time; iterate, do not await. Always
takes SQLAlchemy's ordinary connection (psycopg's server-side cursor needs a
transaction). The connection is held for the whole iteration. `ConfigurationError`
for `chunk < 1`; on psycopg `UnsupportedError` for `INSERT ... RETURNING`.

A `CompoundSelect` (`union`, `union_all`) hydrates **scalars**, not models, through
any of the above; use `rf.alias(Model, of=stmt.subquery())`.

### One-shot writes

#### `await engine.execute(statement, parameters=None, **params) -> Result`

The compatibility track's one-shot, on SQLAlchemy's ordinary connection: a
`SELECT` runs without committing, anything else is committed. `parameters` is a
dict or a list of dicts (executemany), as `AsyncConnection.execute` takes it;
`**params` merges into it. A statement with no result set gives a *closed*
`Result` — `.rowcount` works, `.all()` raises `ResourceClosedError`.

Writes get their columns' Python-side defaults as through Core: a column the
statement leaves out gets its `default=` (an `UPDATE` its `onupdate=`), a scalar
or a callable, which may take a context offering `get_current_parameters()`; in a
multi-row `values([...])` each row's default sees that row's parameters. An
`INSERT`/`UPDATE` executed with parameters is compiled for those parameters' keys
(an executemany's first set), once per key set, so a column they omit is defaulted
or left to its `server_default` rather than sent as NULL; a later set lacking a key
the first had is an error, as in Core. A later set naming a column the first left
out does not set it: the column keeps its default, also as in Core. Executed with
no parameters, a statement writes what it names itself and the defaults:
`execute(insert(t))` inserts a row of defaults.

A list of parameter sets is compiled as an executemany, as Core compiles one, and
cached apart from the single execute: an `INSERT` for one set asks for its
generated key back (`RETURNING`), one for many does not. A list of one set is a
single execute, as in Core. A `CoreQuery` from `engine.prepare()` does the same;
see below.

An `INSERT ... RETURNING` with many sets returns every row, by Core's
"insertmanyvalues": it runs as multi-row statements, a page of sets each
(`insertmanyvalues_page_size`, on `create_async_engine` or as an execution
option; 1000 by default), with
the same SQL and the same rows as Core. Rows come back in parameter order only
with `.returning(..., sort_by_parameter_order=True)`. The observer is called once
per statement sent. An `UPDATE` or `DELETE` with `RETURNING` and many sets is a
`StatementError`, as Core refuses it on these dialects. `execute_many()` is
unchanged: one driver executemany, the driver's report, no rows.

#### `await engine.scalar(...)` / `await engine.scalars(...)`

`execute(...).scalar()` / `.scalars()`; the rows are buffered, so the result
outlives the connection.

#### `await engine.execute_many(statement, params: Sequence[dict]) -> Any`

One compiled statement, many parameter sets, one round trip; returns the driver's
report (asyncpg: `None`). Empty `params` is a no-op. A statement whose SQL is
rewritten per set — an expanding `IN`, a literal-execute bind — is a
`StatementError`; run those one `execute()` each inside a scope.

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
order decides: the scope's, then the engine's, then the statement's. A statement
is compiled once for all maps and the schema filled in per execution, so a tenant
per request is not a compile per request.

`copy_in` follows the same map, on the engine and inside a scope.

A `CoreQuery` from `engine.prepare()` is translated if that engine's own options
or the statement's carry a map; the statement's options keep applying wherever
the prepared query runs, as they would to the statement. One prepared without a map and run in a scope that has one is a
`ConfigurationError`: its SQL already names the schema.

Inside either scope, `engine.fetch_*`, `engine.execute*` and `engine.copy_in`
raise `EngineStateError`: they would take a different pooled connection. The
guard is a `ContextVar`, so a task started with `asyncio.create_task` inside the
block inherits it and gets the same error.

#### `async with engine.acquire() as driver_conn:`

The raw driver connection, for anything the engine does not model. Nothing is
committed.

### Disconnects

A driver exception that `dialect.is_disconnect` recognises invalidates the pooled
connection, on both the direct and the ordinary checkout, so the next borrower
gets a fresh one. Bound scopes (`bind=`) are never invalidated by rowform — the
connection is the caller's.

### After a migration

Statements are prepared where Core prepares them: on asyncpg in SQLAlchemy's
per-connection adapter cache, so `prepared_statement_cache_size` and
`prepared_statement_name_func` apply; on psycopg by psycopg, after
`prepare_threshold` runs. When postgres refuses one prepared before the schema
changed (`cached plan must not change result type`; `cache lookup failed for type`
after an enum is recreated), rowform invalidates as Core does: on asyncpg the
dialect-wide flag Core sets, so Core's statements and rowform's are prepared again;
on psycopg the connection's prepared statements, as the `ROLLBACK` ending a Core
transaction would. A read with no transaction open then runs once more — `around`
sees both round trips, the observer one statement. Inside a transaction the error
is raised (`sa.exc.NotSupportedError`, `sa.exc.InternalError`), as Core raises it.

The generated hydrator is keyed by the DBAPI type codes it was built from and is
rebuilt when the driver reports others, so a column whose type changed decodes as a
fresh engine would; per statement this is an identity check on asyncpg and a
comparison of the type codes on psycopg, never anything per row. Which migrations
are safe for code still running: [GUIDE](GUIDE.md#migrating-under-live-traffic).

### Errors

A driver error is raised as SQLAlchemy raises it: the matching `sa.exc.DBAPIError`
subclass (`IntegrityError`, `OperationalError`, ...) with `.statement`, `.params` and
`.orig`. Code that catches `asyncpg.UniqueViolationError` or `psycopg.errors.*`
directly must catch the SQLAlchemy class instead, or read `.orig` (asyncpg's own
exception is `.orig.__cause__`). Inside a pipeline the error has no `.statement`.

### `engine.prepare(statement) -> CoreQuery`

Compiles once for this engine's dialect. A bare statement is cached under
SQLAlchemy's structural cache key anyway; this is convenience, not speed.

`prepare()` cannot know the parameters a query will run with, and Core compiles
an `INSERT`/`UPDATE` for them. So a prepared write is compiled again the first
time it runs with a new set of parameter keys, or with many sets, and keeps each
compile, as the cache would for a bare statement. Its SQL is Core's: a column the
parameters omit gets its default, and a key beside `.values()` is one more column
to set. A read compiles once.

SQLAlchemy learns the server (its version, its default schema) on an engine's
first connection, and the compiler reads that. The first one-shot on a new engine
therefore connects before it compiles. `prepare()` is synchronous and cannot: on
an engine that has never connected it compiles with SQLAlchemy's defaults, so
prepare after the first query, or inside a scope's lifetime.

## `rf.Connection`

Yielded by `connect()` and `begin()`. Two tracks, told apart by name.

**Compatibility track** — SQLAlchemy's `Result` over rowform's hydrated rows, so
every accessor is the upstream implementation:

| | |
|---|---|
| `await conn.execute(stmt, parameters=None, **params)` | `Result`; a list of dicts is an executemany |
| `await conn.scalar(stmt, ...)` / `await conn.scalars(stmt, ...)` | as `AsyncConnection` |
| `await conn.stream(stmt, *, chunk=1000, ...)` / `stream_scalars(...)` | `AsyncResult` / `AsyncScalarResult` over a server cursor |
| `await conn.exec_driver_sql(sql, parameters=None)` | a literal string on the driver; never returns rows |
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
| `await conn.execute_many(stmt, params)` | the driver's report |
| `await conn.copy_in(table, rows, *, columns=None)` | postgres only |
| `conn.pipeline()` | psycopg only: statements go out without waiting; results and errors arrive at the block's end |
| `conn.connection` / `conn.sa_connection` | the driver connection, and SQLAlchemy's |

The tracks differ in one place: for a single selected entity `execute().all()`
gives `[Row(User,)]` and `fetch_all()` gives `[User]`. At two or more they agree.

`Result.keys()` are Core's: the compiler's names for the selected columns, so a
repeated `id` is `id`, `id_1`, an unnamed expression `anon_1`, `func.count()`
`count_1`. A whole model is keyed by its class name, and a column beside it keeps its
own name even where Core's would be suffixed against the model's columns. A bare
`text()` column, which the compiler cannot name, takes the name the driver reports,
as in Core (`?column?` on postgres, `one` for `text("1 AS one")`); a `stream()` of
such a statement runs to its first chunk before it returns, to learn it. A NULL in a single selected column is a row
like any other: `one()` gives `(None,)`, `scalar_one()` gives `None`.

### `rf.active_connection() -> Connection | None`

The innermost scope open in this task (bound scopes included).

## `rf.Observer`

```python
Observer = Callable[[str, float, int | None, CacheStats | None], None]
```

Called after every statement with the SQL, the driver round-trip in seconds, the
row count (`None` when none are returned; for `fetch_iter`, once with the total),
and what the statement cache did. That last is SQLAlchemy's
`sqlalchemy.engine.interfaces.CacheStats`, the value Core puts in
`context.cache_hit`: `CACHE_HIT`, `CACHE_MISS`, or `NO_CACHE_KEY` for a statement
compiled on every call. It is `None` where nothing was looked up: a hoisted
`CoreQuery`, a raw string, a COPY. Exceptions propagate. `logging.getLogger("rowform")` logs each compile
and each hydrator build (with source) at DEBUG.

## `rf.Around`

```python
Around = Callable[[str], AbstractContextManager[Any]]
```

Called with the SQL (for `copy_in`, `COPY table (columns)`) before every driver
round trip, including a read run again after a migration. The context manager is entered as the statement goes out and exited
when the driver answers or raises, seeing the exception. A stream enters it once per chunk fetched, never across a
`yield`, so a contextvar-based span (OpenTelemetry) is not left current while
the consumer's code runs. Rows are hydrated outside it.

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
prepared at the call, `await db.execute(db.prepare(stmt))`, which looks nothing up.

Driver errors are not `RowformError`s: they are `sa.exc.DBAPIError` subclasses, as in
SQLAlchemy (see [Disconnects](#disconnects) and the Errors note below it).

## Lower level

| | |
|---|---|
| `rf.CoreQuery` | one statement compiled for one dialect: `.sql`, `.returns_rows`, `.is_select`, `.entities`, `.bind(params, extracted, schema_map)`, `.hydrator(dialect, description, type_codes)` |
| `rf.plan(statement, compiled=None) -> Plan` | what the rows mean, from the statement compiled for its dialect when given (without it the FROM list is found by a dialect-less compile, which refuses what only a dialect renders): a from clause selected whole is a model, anything else a scalar (a bare `text()` included); a hand-listed full column list stays scalars. `Plan.wrap` is true at two or more entities |
| `rf.compile_hydrator(plan, dialect, coltypes)` | the generated `rows -> list` function; source on `__source__`; `PlanError` if the column counts disagree |
| `rf.result_processor(column, dialect, coltype)` | the dialect-adapted type's decoder, or `None` for a bare store |
| `rf.Driver` / `rf.driver_for(dialect)` | per-driver `fetch`/`stream`/`execute`/`execute_many`/`copy_in`/`pipeline`/`autocommit`, plus `errors`/`translate` for SQLAlchemy-compatible driver errors and `is_stale`/`invalidate`/`in_transaction`/`type_codes` for a schema that changed; each takes `native(dbapi_connection)`, the driver connection (on asyncpg, SQLAlchemy's adapter around it); the seam a mock replaces |
| `rf.__version__` | single-sourced into the package metadata |
