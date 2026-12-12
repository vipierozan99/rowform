"""The FastAPI worker `bench load`/`bench service run` drive traffic at — plain,
hand-written routes, one named `async def` per case, so a profiler shows real
frames. Each route's path is a `bench micro` contender slug; the duplication
with `contenders.py` is deliberate (this is the HTTP+driver path under load,
that is the mapper in-process).

Every route reads inside `BEGIN`...`COMMIT`, as in `micro/contenders.py`.
`limit` is a query parameter read per request, as a hand-written endpoint would.
Configured from `BENCH_HANDLE` (sqlite path) and `BENCH_PG_DSN`; each backend's
pools open only if its variable is set, because env vars survive the uvicorn
subprocess boundary `launch.py` crosses.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

import asyncpg
import orjson
from fastapi import FastAPI, Query
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

import rowform as rf
from benchmarks.harness.aiosqlite_pool import AiosqlitePool
from benchmarks.shapes.flat import User, UserORM, users_table
from benchmarks.shapes.join import (
    AUTHOR_FIELDS,
    POST_FIELDS,
    Author,
    AuthorORM,
    Post,
    PostORM,
    authors_table,
    posts_table,
)

DB_PATH = os.environ.get("BENCH_HANDLE", "")
PG_DSN = os.environ.get("BENCH_PG_DSN", "")
JSON = "application/json"
DEFAULT_LIMIT = 1000


#: One pool configuration for every contender. This is a *concurrent* load test,
#: so pool size is a first-class variable — running rowform at 1+3 against
#: SQLAlchemy's default 5+10 compares two configurations, not two result layers.
#:
#: `4+0` rather than `1+3`: the same ceiling, but not the same pool. SQLAlchemy
#: *closes* overflow connections on return while asyncpg's pool retains them, so
#: `1+3` had the asyncpg floor holding four connections while every SQLAlchemy
#: contender re-established three per request — a TCP connect plus auth on three
#: quarters of the traffic, charged to one side only. Under `4+0` both retain
#: four, and the saturation point is genuinely shared.
POOL = {"pool_size": 4, "max_overflow": 0}
POOL_MAX = POOL["pool_size"] + POOL["max_overflow"]


def _sa_dsn(path: str) -> str:
    return f"sqlite+aiosqlite:///{path}"


def _sa_dsn_pg(dsn: str, driver: str = "asyncpg") -> str:
    """psycopg-style DSN (`postgresql://...?sslmode=disable`) -> the URL a
    SQLAlchemy dialect wants.

    The query string only goes for asyncpg, whose dialect forwards URL params
    verbatim to `asyncpg.connect()` — which has no `sslmode` kwarg. psycopg
    speaks libpq, so dropping it there would silently ignore the connection
    options this contender is meant to run under.
    """
    url = dsn.replace("postgresql://", f"postgresql+{driver}://", 1)
    return url.split("?", 1)[0] if driver == "asyncpg" else url


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Every pool this worker will hand out connections from, opened once —
    per backend, only if its env var is set. A postgres-only worker
    (`BENCH_HANDLE` unset) must not open the sqlite pools: `AiosqlitePool`
    eagerly connects, and an empty db path kills the worker at startup, which
    broke every `/postgres-*` load case. The routes of an unprovisioned
    backend are never driven (`bench load` only targets the provisioned
    backend's routes) and would 500 on their `None` state if hit by hand."""
    app.state.rowform = None
    app.state.aiosqlite = None
    app.state.sa_engine = None
    if DB_PATH:
        app.state.rf_sa_engine = create_async_engine(_sa_dsn(DB_PATH), **POOL)
        app.state.rowform = rf.Engine(app.state.rf_sa_engine)
        app.state.aiosqlite = await AiosqlitePool.open(DB_PATH, POOL_MAX)
        app.state.sa_engine = create_async_engine(_sa_dsn(DB_PATH), **POOL)

    app.state.pg_rowform = None
    app.state.pg_asyncpg = None
    app.state.pg_sa_engine = None
    if PG_DSN:
        # Same driver on both sides. rowform used to run these routes on psycopg
        # while its comparators ran on asyncpg, so every /postgres-* number was
        # a driver difference and a result-layer difference added together.
        app.state.pg_rf_sa_engine = create_async_engine(_sa_dsn_pg(PG_DSN), **POOL)
        app.state.pg_rowform = rf.Engine(app.state.pg_rf_sa_engine)
        app.state.pg_asyncpg = await asyncpg.create_pool(
            PG_DSN, min_size=POOL_MAX, max_size=POOL_MAX
        )
        app.state.pg_sa_engine = create_async_engine(_sa_dsn_pg(PG_DSN), **POOL)
    try:
        yield
    finally:
        aiosqlite_pool, sa_engine = app.state.aiosqlite, app.state.sa_engine
        if aiosqlite_pool is not None and sa_engine is not None:
            await app.state.rf_sa_engine.dispose()
            await aiosqlite_pool.close()
            await sa_engine.dispose()
        if app.state.pg_rowform is not None:
            await app.state.pg_rf_sa_engine.dispose()
        if app.state.pg_asyncpg is not None:
            await app.state.pg_asyncpg.close()
        if app.state.pg_sa_engine is not None:
            await app.state.pg_sa_engine.dispose()


app = FastAPI(lifespan=lifespan)


@app.get("/noop")
async def noop() -> Response:
    """The floor: routing + ASGI only, no database."""
    return Response(content=b"[]", media_type=JSON)


# --------------------------------------------------------------------------
# flat shape (`users`)
# --------------------------------------------------------------------------


@app.get("/sqlite-flat-rowform")
async def sqlite_flat_rowform(limit: int = Query(default=DEFAULT_LIMIT)) -> Response:
    query = select(User).where(User.is_active == True).where(User.id > 100).limit(limit)
    async with app.state.rf_sa_engine.begin() as sa_conn:
        conn = rf.Connection(app.state.rowform, sa_conn)
        rows = await conn.fetch_all(query)
    return Response(content=orjson.dumps(rows), media_type=JSON)


@app.get("/sqlite-flat-floor-raw-driver-dict")
async def sqlite_flat_floor_raw_driver_dict(limit: int = Query(default=DEFAULT_LIMIT)) -> Response:
    sql = "SELECT id, name, email, is_active FROM users WHERE is_active = 1 AND id > 100 LIMIT ?"
    async with app.state.aiosqlite.acquire() as conn:
        await conn.execute("BEGIN")
        cur = await conn.execute(sql, (limit,))
        rows = await cur.fetchall()
        # Literal BEGIN + the DBAPI's commit, matching rowform on sqlite (`micro/contenders.py`).
        await conn.commit()
    payload = [
        {
            "id": r[0],
            "name": r[1],
            "email": r[2],
            "is_active": bool(r[3]),
        }
        for r in rows
    ]
    return Response(content=orjson.dumps(payload), media_type=JSON)


@app.get("/sqlite-flat-sqlalchemy-core")
async def sqlite_flat_sqlalchemy_core(
    limit: int = Query(default=DEFAULT_LIMIT),
) -> Response:
    stmt = (
        select(users_table)
        .where(users_table.c.is_active == True)
        .where(users_table.c.id > 100)
        .limit(limit)
    )
    async with app.state.sa_engine.begin() as conn:
        result = await conn.execute(stmt)
        payload = [
            {
                "id": row[0],
                "name": row[1],
                "email": row[2],
                "is_active": bool(row[3]),
            }
            for row in result
        ]
    return Response(content=orjson.dumps(payload), media_type=JSON)


@app.get("/sqlite-flat-sqlalchemy-orm")
async def sqlite_flat_sqlalchemy_orm(limit: int = Query(default=DEFAULT_LIMIT)) -> Response:
    stmt = select(UserORM).where(UserORM.is_active == True).where(UserORM.id > 100).limit(limit)
    names = [str(c.name) for c in UserORM.__table__.columns]
    async with AsyncSession(app.state.sa_engine) as session, session.begin():
        users = (await session.execute(stmt)).scalars().all()
        payload = [{name: getattr(u, name) for name in names} for u in users]
    return Response(content=orjson.dumps(payload), media_type=JSON)


# --------------------------------------------------------------------------
# join shape (`j_authors` x `j_posts`)
# --------------------------------------------------------------------------


@app.get("/sqlite-join-rowform")
async def sqlite_join_rowform(limit: int = Query(default=DEFAULT_LIMIT)) -> Response:
    query = (
        select(Author, Post)
        .join(Post, Post.author_id == Author.id)
        .where(Author.is_active == True)
        .where(Post.score > 100)
        .limit(limit)
    )
    async with app.state.rf_sa_engine.begin() as sa_conn:
        conn = rf.Connection(app.state.rowform, sa_conn)
        pairs = await conn.fetch_all(query)
    payload = [{"author": author, "post": post} for author, post in pairs]
    return Response(content=orjson.dumps(payload), media_type=JSON)


@app.get("/sqlite-join-sqlalchemy-core")
async def sqlite_join_sqlalchemy_core(
    limit: int = Query(default=DEFAULT_LIMIT),
) -> Response:
    stmt = (
        select(authors_table, posts_table)
        .join(posts_table, posts_table.c.author_id == authors_table.c.id)
        .where(authors_table.c.is_active == True)
        .where(posts_table.c.score > 100)
        .limit(limit)
    )

    async with app.state.sa_engine.begin() as conn:
        result = await conn.execute(stmt)
        payload = [
            {
                "author": {
                    "id": row[0],
                    "name": row[1],
                    "email": row[2],
                    "is_active": bool(row[3]),
                },
                "post": {
                    "id": row[4],
                    "author_id": row[5],
                    "title": row[6],
                    "score": row[7],
                    "published": bool(row[8]),
                },
            }
            for row in result
        ]
    return Response(content=orjson.dumps(payload), media_type=JSON)


@app.get("/sqlite-join-sqlalchemy-orm")
async def sqlite_join_sqlalchemy_orm(limit: int = Query(default=DEFAULT_LIMIT)) -> Response:
    stmt = (
        select(AuthorORM, PostORM)
        .join(PostORM, PostORM.author_id == AuthorORM.id)
        .where(AuthorORM.is_active == True)
        .where(PostORM.score > 100)
        .limit(limit)
    )
    async with AsyncSession(app.state.sa_engine) as session, session.begin():
        pairs = (await session.execute(stmt)).all()
        payload = [
            {
                "author": {name: getattr(a, name) for name in AUTHOR_FIELDS},
                "post": {name: getattr(p, name) for name in POST_FIELDS},
            }
            for a, p in pairs
        ]
    return Response(content=orjson.dumps(payload), media_type=JSON)


# --------------------------------------------------------------------------
# flat shape (`users`), postgres backend
# --------------------------------------------------------------------------


@app.get("/postgres-flat-rowform")
async def postgres_flat_rowform(limit: int = Query(default=DEFAULT_LIMIT)) -> Response:
    query = select(User).where(User.is_active == True).where(User.id > 100).limit(limit)
    async with app.state.pg_rf_sa_engine.begin() as sa_conn:
        conn = rf.Connection(app.state.pg_rowform, sa_conn)
        rows = await conn.fetch_all(query)
    return Response(content=orjson.dumps(rows), media_type=JSON)


@app.get("/postgres-flat-floor-raw-driver-dict")
async def postgres_flat_floor_raw_driver_dict(limit: int = Query(default=DEFAULT_LIMIT)) -> Response:
    sql = "SELECT id, name, email, is_active FROM users WHERE is_active AND id > 100 LIMIT $1"
    async with app.state.pg_asyncpg.acquire() as conn, conn.transaction():
        rows = await conn.fetch(sql, limit)
    payload = [dict(r) for r in rows]
    return Response(content=orjson.dumps(payload), media_type=JSON)


@app.get("/postgres-flat-sqlalchemy-core")
async def postgres_flat_sqlalchemy_core(
    limit: int = Query(default=DEFAULT_LIMIT),
) -> Response:
    stmt = (
        select(users_table)
        .where(users_table.c.is_active == True)
        .where(users_table.c.id > 100)
        .limit(limit)
    )
    async with app.state.pg_sa_engine.begin() as conn:
        result = await conn.execute(stmt)
        payload = [
            {
                "id": row[0],
                "name": row[1],
                "email": row[2],
                "is_active": bool(row[3]),
            }
            for row in result
        ]
    return Response(content=orjson.dumps(payload), media_type=JSON)


@app.get("/postgres-flat-sqlalchemy-orm")
async def postgres_flat_sqlalchemy_orm(
    limit: int = Query(default=DEFAULT_LIMIT),
) -> Response:
    stmt = select(UserORM).where(UserORM.is_active == True).where(UserORM.id > 100).limit(limit)
    names = [str(c.name) for c in UserORM.__table__.columns]
    async with AsyncSession(app.state.pg_sa_engine) as session, session.begin():
        users = (await session.execute(stmt)).scalars().all()
        payload = [{name: getattr(u, name) for name in names} for u in users]
    return Response(content=orjson.dumps(payload), media_type=JSON)


# --------------------------------------------------------------------------
# join shape (`j_authors` x `j_posts`), postgres backend
# --------------------------------------------------------------------------


@app.get("/postgres-join-rowform")
async def postgres_join_rowform(limit: int = Query(default=DEFAULT_LIMIT)) -> Response:
    query = (
        select(Author, Post)
        .join(Post, Post.author_id == Author.id)
        .where(Author.is_active == True)
        .where(Post.score > 100)
        .limit(limit)
    )
    async with app.state.pg_rf_sa_engine.begin() as sa_conn:
        conn = rf.Connection(app.state.pg_rowform, sa_conn)
        pairs = await conn.fetch_all(query)
    payload = [{"author": author, "post": post} for author, post in pairs]
    return Response(content=orjson.dumps(payload), media_type=JSON)


@app.get("/postgres-join-sqlalchemy-core")
async def postgres_join_sqlalchemy_core(
    limit: int = Query(default=DEFAULT_LIMIT),
) -> Response:
    stmt = (
        select(authors_table, posts_table)
        .join(posts_table, posts_table.c.author_id == authors_table.c.id)
        .where(authors_table.c.is_active == True)
        .where(posts_table.c.score > 100)
        .limit(limit)
    )
    async with app.state.pg_sa_engine.begin() as conn:
        result = await conn.execute(stmt)
        payload = [
            {
                "author": {
                    "id": row[0],
                    "name": row[1],
                    "email": row[2],
                    "is_active": bool(row[3]),
                },
                "post": {
                    "id": row[4],
                    "author_id": row[5],
                    "title": row[6],
                    "score": row[7],
                    "published": bool(row[8]),
                },
            }
            for row in result
        ]
    return Response(content=orjson.dumps(payload), media_type=JSON)


@app.get("/postgres-join-sqlalchemy-orm")
async def postgres_join_sqlalchemy_orm(
    limit: int = Query(default=DEFAULT_LIMIT),
) -> Response:
    stmt = (
        select(AuthorORM, PostORM)
        .join(PostORM, PostORM.author_id == AuthorORM.id)
        .where(AuthorORM.is_active == True)
        .where(PostORM.score > 100)
        .limit(limit)
    )
    async with AsyncSession(app.state.pg_sa_engine) as session, session.begin():
        pairs = (await session.execute(stmt)).all()
        payload = [
            {
                "author": {name: getattr(a, name) for name in AUTHOR_FIELDS},
                "post": {name: getattr(p, name) for name in POST_FIELDS},
            }
            for a, p in pairs
        ]
    return Response(content=orjson.dumps(payload), media_type=JSON)
