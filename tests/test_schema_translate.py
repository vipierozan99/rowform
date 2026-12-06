"""`schema_translate_map`: one set of tables, the schema chosen per execution.

SQLAlchemy compiles such a statement with a placeholder where the schema goes and
fills it in when the statement runs, from the execution options in force: the
engine's, the connection's or the statement's. rowform compiles and runs
statements itself, so it has to do both halves or a tenant's query goes to the
schema named in the model.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from conftest import engine_at, pg_url, sqlite_url
from sqlalchemy.engine.interfaces import CacheStats

import rowform as rf

#: Declared in a schema that does not exist; every test reaches it through a map.
ITEMS = sa.Table(
    "t_translated",
    sa.MetaData(schema="tenant"),
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String),
)
#: The same table where it really is: the connection's default schema.
REAL = sa.Table(
    "t_translated",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String),
)
HOME = {"tenant": None}
ALL = sa.select(ITEMS).order_by(ITEMS.c.id)


@pytest.fixture(params=["sqlite", "asyncpg", "psycopg"])
def url(request) -> str:
    if request.param == "sqlite":
        return sqlite_url(request.getfixturevalue("sqlite_path"))
    return pg_url(request.getfixturevalue("pg_dsn"), request.param)


@pytest.fixture
async def plain(url):
    """An engine with no map, and the real table holding two rows."""
    async with engine_at(url) as db:
        await db.drop_all(REAL.metadata)
        await db.create_all(REAL.metadata)
        await db.execute(sa.insert(REAL), [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}])
        yield db
        await db.drop_all(REAL.metadata)


@pytest.fixture
async def mapped(url, plain):
    """An engine whose own execution options carry the map."""
    async with engine_at(url, execution_options={"schema_translate_map": HOME}) as db:
        yield db


class TestTheEnginesMap:
    async def test_reads(self, mapped):
        assert await mapped.fetch_all(ALL) == [(1, "a"), (2, "b")]
        assert await mapped.fetch_one(ALL) == (1, "a")
        assert [row async for row in mapped.fetch_iter(ALL)] == [(1, "a"), (2, "b")]

    async def test_writes(self, mapped):
        await mapped.execute(sa.insert(ITEMS).values(id=3, name="c"))
        await mapped.execute(sa.insert(ITEMS), [{"id": 4, "name": "d"}, {"id": 5, "name": "e"}])
        await mapped.execute(sa.update(ITEMS).where(ITEMS.c.id == 3).values(name="C"))
        assert await mapped.fetch_all(sa.select(ITEMS.c.name).where(ITEMS.c.id >= 3)) == [
            "C",
            "d",
            "e",
        ]

    async def test_it_agrees_with_core(self, mapped):
        async with mapped.sa_engine.connect() as conn:
            core = [tuple(row) for row in await conn.execute(ALL)]
        assert await mapped.fetch_all(ALL) == core

    async def test_a_hoisted_query(self, mapped):
        assert await mapped.fetch_all(mapped.prepare(ALL)) == [(1, "a"), (2, "b")]


class TestAScopesMap:
    async def test_set_where_the_scope_opens(self, plain):
        async with plain.begin(schema_translate_map=HOME) as conn:
            assert await conn.fetch_all(ALL) == [(1, "a"), (2, "b")]
            await conn.execute(sa.insert(ITEMS).values(id=3, name="c"))
            assert (await conn.execute(ALL)).all() == [(1, "a"), (2, "b"), (3, "c")]

    async def test_set_on_a_connection_rowform_is_bound_to(self, plain):
        async with plain.sa_engine.connect() as sa_conn:
            await sa_conn.execution_options(schema_translate_map=HOME)
            async with plain.connect(bind=sa_conn) as conn:
                assert await conn.fetch_all(ALL) == [(1, "a"), (2, "b")]

    async def test_a_query_hoisted_without_the_map_is_refused(self, plain):
        """It was compiled with the schema written in, so it cannot be translated;
        running it would read the model's schema and say nothing."""
        hoisted = plain.prepare(ALL)
        async with plain.begin(schema_translate_map=HOME) as conn:
            with pytest.raises(rf.ConfigurationError, match="schema_translate_map"):
                await conn.fetch_all(hoisted)


class TestAStatementsMap:
    async def test_it_is_honoured(self, plain):
        assert await plain.fetch_all(ALL.execution_options(schema_translate_map=HOME)) == [
            (1, "a"),
            (2, "b"),
        ]

    async def test_a_hoisted_query_keeps_it(self, plain):
        """Prepared, the statement's own options still apply where it runs, as
        they would to the statement."""
        hoisted = plain.prepare(ALL.execution_options(schema_translate_map=HOME))
        assert await plain.fetch_all(hoisted) == [(1, "a"), (2, "b")]
        insert = sa.insert(ITEMS).execution_options(schema_translate_map=HOME)
        await plain.execute(plain.prepare(insert), {"id": 3, "name": "c"})
        assert await plain.fetch_all(hoisted) == [(1, "a"), (2, "b"), (3, "c")]


class TestOneStatementManyMaps:
    async def test_with_and_without_a_map_are_two_statements(self, plain):
        """Compiled with a map the SQL holds a placeholder, without one the schema:
        the two must not share a cache entry."""
        async with plain.begin(schema_translate_map=HOME) as conn:
            assert len(await conn.fetch_all(ALL)) == 2
        with pytest.raises(sa.exc.DBAPIError):
            await plain.fetch_all(ALL)
        async with plain.begin(schema_translate_map=HOME) as conn:
            assert len(await conn.fetch_all(ALL)) == 2

    async def test_two_maps_share_one_compiled_statement(self, plain):
        """The map is applied when the statement runs, so a tenant per request does
        not mean a compile per request."""
        seen: list[object] = []
        plain.observer = lambda sql, seconds, rows, cache: seen.append(cache)
        for target in (None, plain.dialect.default_schema_name, None):
            async with plain.begin(schema_translate_map={"tenant": target}) as conn:
                assert len(await conn.fetch_all(ALL)) == 2
        assert seen[1:] == [CacheStats.CACHE_HIT, CacheStats.CACHE_HIT]


#: A map that sends the table somewhere it is not, so the map in force shows in
#: whether the statement runs at all.
LOST = {"tenant": "nowhere"}
MAPS = {"none": None, "home": HOME, "lost": LOST}


async def _outcome(run):
    try:
        return await run()
    except sa.exc.DBAPIError:
        return "failed"


@pytest.mark.parametrize("on_statement", MAPS)
@pytest.mark.parametrize("on_scope", MAPS)
@pytest.mark.parametrize("on_engine", MAPS)
class TestWhichMapWins:
    """The engine, the connection and the statement can each carry a map. Core
    lets the connection's override the statement's, and a connection starts from
    its engine's; rowform has to pick the same one or the two disagree about
    which schema a query reads."""

    async def test_as_core_does(self, url, plain, on_engine, on_scope, on_statement):
        options = {"schema_translate_map": MAPS[on_engine]} if MAPS[on_engine] else {}
        scope = {"schema_translate_map": MAPS[on_scope]} if MAPS[on_scope] else {}
        statement = ALL
        if MAPS[on_statement]:
            statement = ALL.execution_options(schema_translate_map=MAPS[on_statement])

        async with engine_at(url, execution_options=options) as db:

            async def core():
                async with db.sa_engine.connect() as conn:
                    await conn.execution_options(**scope)
                    return [tuple(row) for row in await conn.execute(statement)]

            async def scoped():
                async with db.begin(**scope) as conn:
                    return await conn.fetch_all(statement)

            expected = await _outcome(core)
            assert await _outcome(scoped) == expected
            if not scope:
                assert await _outcome(lambda: db.fetch_all(statement)) == expected
            winner = MAPS[on_scope] or MAPS[on_engine] or MAPS[on_statement]
            assert expected == ([(1, "a"), (2, "b")] if winner is HOME else "failed")


class TestCopyIn:
    """COPY is not a compiled statement, so nothing above covers it: the schema
    it writes to is worked out from the same options by hand."""

    @pytest.fixture
    async def elsewhere(self, plain):
        """The same table in a second schema that does exist."""
        if plain.dialect.name != "postgresql":
            pytest.skip("COPY is a postgres feature")
        other = REAL.to_metadata(sa.MetaData(), schema="rf_elsewhere")
        async with plain.sa_engine.begin() as conn:
            await conn.execute(sa.schema.CreateSchema("rf_elsewhere", if_not_exists=True))
            await conn.run_sync(other.create)
        yield other
        async with plain.sa_engine.begin() as conn:
            await conn.execute(sa.schema.DropSchema("rf_elsewhere", cascade=True))

    async def test_the_engines_map(self, mapped, elsewhere):
        assert await mapped.copy_in(ITEMS, [{"id": 3, "name": "c"}]) == 1
        assert await mapped.fetch_all(sa.select(REAL.c.id)) == [1, 2, 3]

    async def test_a_scopes_map_over_the_engines(self, mapped, elsewhere):
        async with mapped.begin(schema_translate_map={"tenant": "rf_elsewhere"}) as conn:
            await conn.copy_in(ITEMS, [{"id": 3, "name": "c"}])
        assert await mapped.fetch_all(sa.select(elsewhere.c.id)) == [3]
        assert await mapped.fetch_all(sa.select(REAL.c.id)) == [1, 2]

    async def test_no_map_writes_where_the_table_says(self, plain, elsewhere):
        await plain.copy_in(elsewhere, [{"id": 3, "name": "c"}])
        assert await plain.fetch_all(sa.select(elsewhere.c.id)) == [3]
