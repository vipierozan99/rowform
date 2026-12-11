# Test gaps: plan

From a review of the suite on 2026-12-11: full run under coverage against sqlite,
asyncpg and psycopg (97% line+branch), plus probes against Core. Each item lands as
its own commit with its test; docs are updated in one pass at the end, from the
"Stale docs" list below.

## 0. Bug: the planner compiles every SELECT a second time, without a dialect

`planner._nullable_froms` calls `Select.get_final_froms()`, which SQLAlchemy
implements by compiling the whole statement with `StrSQLCompiler`. Anything only
the real dialect can render fails there, though Core runs it:

- `select(t.c.arr[1:2])` on a postgres `ARRAY` → `UnsupportedCompilationError`
  from `execute` and `fetch_all`, on asyncpg and psycopg.
- any element registered with `@compiles(X, "postgresql")` only.

It is also a second full compile per cache miss.

- [x] Failing tests: an ARRAY slice end to end on postgres, a dialect-only
      `@compiles` element through `fetch_all`.
- [x] Fix: `CoreQuery` passes its compiled statement to `plan()`, which reads the
      FROM list from `compiled.compile_state.froms`. `rf.plan(stmt)` without one
      keeps `get_final_froms()`.
- [x] Pin the coupling: `compile_state.froms` has the joins `get_final_froms()`
      has, over the planner's matrix; list it in `pyproject.toml`.

## 1. Generated reads beyond one table

`test_property_hydration.py` generates projections of one sqlite table with one
row. The planner's hard cases — joins, outer joins, aliases, subqueries, CTEs,
unions, `text()` columns, labels, two models in a row — are only covered by the
fixed matrix, and its fallbacks (`planner.py:84`, `:93`) never run.

- [x] A statement generator over the conftest Author/Book/Tag schema: FROM shapes
      (table, alias, inner/outer/full join, subquery, CTE), a selected list mixing
      whole entities, columns, labels and expressions, WHERE/ORDER/LIMIT,
      sometimes a UNION. Run on sqlite, asyncpg and psycopg; Core is the oracle
      for rows, values and types, and both must refuse alike.
- [x] Checked it bites: with outer-join nullability or a model's column order
      broken in the planner, it fails within a few examples. 6,000 examples
      across two seeds found nothing in the planner itself.
- [x] A bare `text()` column's `Result` key was its text (`'t'`, `1 AS one`),
      where Core's is the name the driver reports (`?column?` on postgres,
      `one`). Decided: match Core. A statement with such a column reads the
      driver's names on its first run (psycopg only then, for cost); a stream of
      one runs to its first chunk before returning, as Core's has executed by
      then. The generator now compares keys with `text()` too.

## 2. Postgres-only types

Nothing pins ARRAY, JSONB, INTERVAL, TIMESTAMPTZ, BigInteger, INET, ranges,
HSTORE, MONEY or a `TypeDecorator` against Core. All match today (probed on both
drivers). The value strategies also skip NaN/±inf floats, 64-bit ints and
timezone-aware datetimes.

- [x] A postgres-type equivalence test, generated values, both drivers, whole
      entity and single-column projections (including element access).
- [x] Widen the sqlite value strategies: NaN/±inf, 64-bit ints, a
      `TypeDecorator` column.
- [x] Found on the way: `Plan.__repr__` compiled a column with no dialect, and
      `verify_cache` compared plans by that repr, so a cache hit on an ARRAY
      slice failed under verification.

## 3. `verify_cache`'s own failure branches

The suite's cache oracle never reports a mismatch in the suite: `verify.py:46,
67, 73, 88-89` are uncovered, so a regression that made it always pass would go
unnoticed.

- [x] One test per branch, each feeding a deliberately divergent pair. The plan
      branch is reachable only by a direct call: the engine keys on the models.
- [x] Found on the way: the report named whichever differing attribute a set
      iterated first, so the same fault read differently per hash seed.

## 4. Stateful: rowform and Core sharing one transaction

`test_bind.py` checks hand-picked sequences. Goal 2 is a claim about any sequence.

- [x] A Hypothesis state machine over one `AsyncSession` (and one
      `AsyncConnection`): Core writes, rowform writes, reads through both,
      savepoints, rollbacks, commit. After every step both see the rows a plain
      model predicts.
- [x] Checked it bites: with `bind=` ignored, it fails on the first read.
      200 sequences of 50 steps per driver found nothing.

## 5. Cancellation at random points

`test_cancellation.py` cancels at fixed points.

- [x] Cancel reads, streams and scoped writes after a generated delay or at a
      generated driver call; afterwards the pool is whole, the next checkout is
      clean and nothing uncommitted survived.
- [x] Done by injection rather than delay: the k-th driver call (fetch,
      execute, executemany, entering a transaction, a stream's chunk) cancels
      its own task, before or after its work, so a failure shrinks and replays.
- [x] Checked it bites: with `_checkout` swallowing the cancellation, it fails
      on the first example. Three seeds found nothing in rowform.

## 6. Small untested refusals and pass-throughs

- [x] `query.py:321` — a default rowform cannot fill client-side.
- [x] `query.py:128` — result metadata of a statement that returns no rows.
- [x] `Connection.scalar`, `close`, `execution_options`, `closed`, `begin`,
      `__repr__` (`connection.py`).
- [x] Declaration errors: `__tablename__` with no `Mapped[]` fields, one
      `mapped_column()` in two class bodies, a non-FromClause `__table__`
      (`model.py:205, 386, 406`).
- [x] A stale prepared statement whose retry fails again (`engine.py:895`).
- [x] A driver error during `copy_in` (`engine.py:508`).

## 7. Search harder, measure test strength

- [x] `ROWFORM_HYPOTHESIS_SCALE` multiplies every generated test's examples (a
      profile cannot: each test's own `max_examples` overrides it); the weekly
      canary sets it to 10.
- [x] One mutation-testing run (mutmut) over `rowform/`; record the score and
      surviving mutants, fix the tests they point at. Not a CI job.

      mutmut 3.10, sqlite only (no server or poolers in the run), over every
      module except `model.py` (its import-time code fails mutmut's forced-fail
      check) and `drivers.py`. First run: 2170 mutants, 1672 killed, 484
      survived, 11 with no test. Survivors were in pg-only code (`_copy_in`,
      the stale-statement retry, `_chunks`, asyncpg status parsing) and in
      `Connection`, where no test gave a scope any parameters.

      After the tests below, the modules they cover were run again (killed /
      survived): planner 208/16, verify 101/5, result 91/25, connection 335/56,
      query 245/49. What is left there was checked by hand:
      - equivalent: `_selected`'s `is_select` test (`exported_columns` is
        `selected_columns` on a select), `getattr` defaults of `None` against
        `()`, `_check=None`, `_shape`'s tag strings, message case changes;
      - unreachable while declarations are checked: `_match_model`'s width and
        foreign-column guards (a model declares exactly its from clause's
        columns);
      - a row-building cost only: `_scalar_source`/`result_for` mutants that
        wrap every row in a tuple, which `.scalars()` then unwraps;
      - pg-only: `rowcount_of`, `CoreQuery._shape`'s named-bind path;
      - killed in the suite, not in the run: cache-status mutants, whose tests
        (`own_cache`) are deselected there because mutmut runs pytest twice in
        one process. Checked by applying two by hand.

      What the run found:
      - **A bug.** A join nested on the right, `a JOIN (b LEFT JOIN c)`, comes
        wrapped in a `FromGrouping`; the planner's walk stopped there, so an
        unmatched `c` hydrated as an object full of `None`. Fixed.
      - **A false negative in `verify`.** It skipped any attribute whose
        cached value came from SQLAlchemy, which hid a type held on one side
        and `None` on the other. The skip now needs the same class on both.
      - Tests: every `Connection` method sends its bind values and literals;
        a scope's statements report their SQL, time and cache status; a
        compound whose first select alone has `text()`; `text()` in
        RETURNING; `Result.keys()` after two models; a supplied value that
        must not stop the later defaults; each mismatch message's detail; a
        plan that differs only in the model class.

      mutmut is now a dev dependency, configured in `pyproject.toml` and run
      with `just mutate` (CONTRIBUTING.md). Run from the repo on the final
      code, `drivers.py` included, `own_cache` tests left out: 2500 mutants,
      2205 caught (2196 killed, 7 timeouts, 2 crashes), 214 survived, 81
      reached by no selected test (the postgres drivers' streams, COPY and
      error translation) — 91% of the tested mutants, against 77% at first.
      Two survivors pointed at the new code and now have tests: a cancelled
      sqlite stream between chunks, and the chunk-size guard on a stream that
      learnt its column names. The rest are of the kinds listed above; most
      (`_chunks`, `_run_many`, `_bind_in`, `_fetch`'s stale retry) are in
      engine code that only the postgres runs reach.

## Found on the way

- [x] A sqlite read cancelled inside `begin()` took the statement's whole run
      to unwind (41s in `test_cancellation.py`): the scope's ROLLBACK queued
      behind it in aiosqlite's thread before `_checkout` could interrupt it.
      `begin()` interrupts first now; `cancel_after` requires a prompt unwind.
- [x] The same wait inside `begin_nested()`, or inside a transaction of an
      `AsyncConnection` rowform was bound to: the rollback is SQLAlchemy's. The
      sqlite driver now interrupts a read where the cancellation lands, or any
      statement outside a transaction. Not a write inside one: sqlite rolls the
      whole transaction back, so a savepoint's ROLLBACK TO would fail and turn
      the `CancelledError` into an `OperationalError`. `begin()` still
      interrupts a write, safely; one cancelled inside a savepoint waits, as it
      does under Core.

## Stale docs (updated in one pass)

- [x] `docs/API.md`: `rf.plan(statement, compiled=None)`; a bare `text()`
      column's key, stated against Core's.
- [x] `CONTRIBUTING.md`: the generated tests, Core as their oracle, and
      `ROWFORM_HYPOTHESIS_SCALE`; `just mutate`.
- [x] `docs/API.md`: a bare `text()` column's key now matches Core's.
