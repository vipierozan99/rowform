"""An executemany fills Python-side defaults as Core fills them.

Core compiles an executemany for the keys of its first parameter set. A column
that set leaves out gets its `default=`/`onupdate=` in every set, including a
later set that names the column: the value there is ignored.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import engine_at, pg_url, sqlite_url

import rowform as rf

T = sa.Table(
    "t_many_defaults",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String),
    sa.Column("size", sa.Integer, default=7),
    sa.Column("made", sa.Integer, default=lambda: 8),
    sa.Column("stamp", sa.Integer, onupdate=9),
)
INSERTS = [{"name": "b"}, {"name": "c", "size": 3, "made": 4}]
UPDATE = sa.update(T).where(T.c.name == sa.bindparam("who"))
UPDATES = [{"who": "b", "name": "B"}, {"who": "c", "name": "C", "stamp": 1}]
ROWS = sa.select(T.c.name, T.c.size, T.c.made, T.c.stamp).order_by(T.c.id)


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request) -> str:
    if request.param == "sqlite":
        return sqlite_url(request.getfixturevalue("sqlite_path"))
    return pg_url(request.getfixturevalue("pg_dsn"), request.param)


@pytest.fixture
async def db(url):
    async with engine_at(url) as db:
        await db.drop_all(T.metadata)
        await db.create_all(T.metadata)
        yield db
        await db.drop_all(T.metadata)


async def _cores(db) -> list[tuple]:
    """The rows Core leaves behind, rolled back."""
    async with db.sa_engine.connect() as conn:
        await conn.execute(sa.insert(T), INSERTS)
        await conn.execute(UPDATE, UPDATES)
        rows = [tuple(row) for row in await conn.execute(ROWS)]
        await conn.rollback()
    return rows


@pytest.mark.parametrize("prepared", [False, True], ids=["bare", "prepared"])
class TestAKeyOnlyALaterSetCarries:
    async def test_gets_the_default_as_in_core(self, db, prepared):
        expected = await _cores(db)
        assert expected == [("B", 7, 8, 9), ("C", 7, 8, 9)]
        insert, update = sa.insert(T), UPDATE
        if prepared:
            insert, update = db.prepare(insert), db.prepare(update)
        await db.execute(insert, INSERTS)
        await db.execute(update, UPDATES)
        assert [tuple(row) for row in await db.execute(ROWS)] == expected


class TestAKeyTheFirstSetCarries:
    async def test_keeps_each_sets_value(self, db):
        await db.execute(sa.insert(T), [{"name": "b", "size": 1}, {"name": "c", "size": 2}])
        assert await db.fetch_all(sa.select(T.c.size).order_by(T.c.id)) == [1, 2]


@pytest.mark.parametrize("parameters", [None, {}, [{}]], ids=["none", "empty", "list-of-empty"])
class TestNoParameters:
    async def test_writes_the_defaults_as_in_core(self, db, parameters):
        """Core compiles for no keys, not for every column: the row is the
        defaults, where naming every column would demand a value for each."""
        async with db.sa_engine.connect() as conn:
            await conn.execute(sa.insert(T), parameters)
            expected = [tuple(row) for row in await conn.execute(ROWS)]
            await conn.rollback()
        assert expected == [(None, 7, 8, None)]
        await db.execute(sa.insert(T), parameters)
        assert [tuple(row) for row in await db.execute(ROWS)] == expected


class TestAQueryCompiledWithoutItsKeys:
    def test_keeps_a_value_given_to_bind(self):
        """`CoreQuery(insert(t))` lists every defaulted column, so `bind()` must
        not put the default over a value it is handed."""
        query = rf.CoreQuery(sa.insert(T), sa.create_engine("sqlite://").dialect)
        _, bound = query.bind({"id": 1, "name": "b", "size": 3, "made": 4, "stamp": 5})
        assert bound == (1, "b", 3, 4, 5)
