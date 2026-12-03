"""A one-shot on a new engine compiles for the server it is about to reach.

SQLAlchemy learns the server on a dialect's first connection: its version, its
default schema, whether backslashes escape. The compiler reads those (postgres
before 14 has no JSONB subscripting, for one), and rowform caches what it
compiles, so a statement compiled before the first connection would keep SQL
written for a server nobody had asked yet.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import engine_at, pg_url, sqlite_url
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.expression import ColumnClause

pytestmark = pytest.mark.own_cache

#: What the dialect knew of the server each time `Probe` was compiled.
KNOWN: list[object] = []


class Probe(ColumnClause):
    inherit_cache = True


@compiles(Probe)
def _record(element, compiler, **kw):
    # SQLAlchemy also compiles with a throwaway dialect to work out a
    # statement's FROM list; only the engine's own compile is of interest.
    if compiler.dialect.name != "default":
        KNOWN.append(compiler.dialect.server_version_info)
    return "1"


STATEMENT = sa.select(Probe("probe", sa.Integer))


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
async def fresh(request):
    """An engine that has never connected."""
    if request.param == "sqlite":
        url = sqlite_url(request.getfixturevalue("sqlite_path"))
    else:
        url = pg_url(request.getfixturevalue("pg_dsn"), request.param)
    KNOWN.clear()
    async with engine_at(url) as db:
        assert db.dialect.server_version_info is None
        yield db


class TestTheFirstOneShot:
    async def test_fetch_all(self, fresh):
        assert await fresh.fetch_all(STATEMENT) == [1]
        assert KNOWN == [fresh.dialect.server_version_info]

    async def test_fetch_one(self, fresh):
        assert await fresh.fetch_one(STATEMENT) == 1
        assert KNOWN == [fresh.dialect.server_version_info]

    async def test_fetch_iter(self, fresh):
        assert [row async for row in fresh.fetch_iter(STATEMENT)] == [1]
        assert KNOWN == [fresh.dialect.server_version_info]

    async def test_execute(self, fresh):
        assert (await fresh.execute(STATEMENT)).scalar() == 1
        assert KNOWN == [fresh.dialect.server_version_info]
