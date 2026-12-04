"""get_affordable_models (market MCP server): the newest model year a budget can buy, per model.

These tests FAIL until you write the tool (mcp_servers/market/server.py). They run against a
throwaway `afford_test` schema with hand-made rows, as the read-only role, so a query that
touches an eval label (is_price_outlier) fails here too. Needs Postgres; no API key.

Run: python -m pytest tests/test_affordable_models.py -q

The data (prices in lakh; every row Lahore, manual, petrol, 60,000 km unless noted):

    Toyota Corolla  2017: 34 35 36 36 37 38                       (6, median 36)
    (Sedan, note)   2018: 38 39 40 manual + 41 42 43 44 automatic (7, median 41)
                    2019: 46 47 48 48 49 50, automatic            (6, median 48)
                    2020: 30 30 30                                (3: too few, always ignored)
    Honda Civic     2016: 40 41 42 43 44                          (5, median 42)
    (Sedan, note)   2017: 48 49 50 51 52, Karachi, automatic      (5, median 50)
    Suzuki Alto     2022: 24 24.5 25 25 25.5 26 26 27, Karachi, 40,000 km (8, median 25.25)
    (Hatchback, note) 2023: 28 29 30 31 32, 10,000 km             (5, median 30)
    Changan Alsvin  2022: 38 39 40 40 41 42                       (6, median 40; no note)
    (Sedan)
    Toyota Fortuner 2018: 90 95 100 105 110, diesel               (5, median 100)
    (SUV, note)
"""

import json
import sys
from pathlib import Path

import anyio
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
psycopg = pytest.importorskip("psycopg")
pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from db import config  # noqa: E402
from mcp_servers.market import server as market  # noqa: E402
from rag import ingest_knowledge as ik  # noqa: E402

SCHEMA = "afford_test"
L = 100_000   # one lakh


def group(make, model, year, prices_lakh, *, city="Lahore", transmission="manual",
          body="Sedan", fuel="petrol", mileage=60_000):
    return [(make, model, year, round(p * L), city, transmission, body, fuel, mileage)
            for p in prices_lakh]


ROWS = (
    group("Toyota", "Corolla", 2017, [34, 35, 36, 36, 37, 38])
    + group("Toyota", "Corolla", 2018, [38, 39, 40])
    + group("Toyota", "Corolla", 2018, [41, 42, 43, 44], transmission="automatic")
    + group("Toyota", "Corolla", 2019, [46, 47, 48, 48, 49, 50], transmission="automatic")
    + group("Toyota", "Corolla", 2020, [30, 30, 30])
    + group("Honda", "Civic", 2016, [40, 41, 42, 43, 44])
    + group("Honda", "Civic", 2017, [48, 49, 50, 51, 52], city="Karachi", transmission="automatic")
    + group("Suzuki", "Alto", 2022, [24, 24.5, 25, 25, 25.5, 26, 26, 27], city="Karachi",
            body="Hatchback", mileage=40_000)
    + group("Suzuki", "Alto", 2023, [28, 29, 30, 31, 32], body="Hatchback", mileage=10_000)
    + group("Changan", "Alsvin", 2022, [38, 39, 40, 40, 41, 42])
    + group("Toyota", "Fortuner", 2018, [90, 95, 100, 105, 110], body="SUV", fuel="diesel")
)


@pytest.fixture(scope="module")
def db():
    try:
        owner = psycopg.connect(config.database_url(), connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable at DATABASE_URL (docker compose up -d)")
    if not owner.execute("SELECT 1 FROM pg_roles WHERE rolname = 'mandi_readonly'").fetchone():
        owner.close()
        pytest.skip("mandi_readonly role missing (python db/migrate.py)")
    owner.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    owner.execute(f"CREATE SCHEMA {SCHEMA}")
    for t in ("market_comparables", "knowledge_chunks"):
        owner.execute(f"CREATE TABLE {SCHEMA}.{t} (LIKE public.{t} INCLUDING ALL)")
    owner.execute(f"GRANT USAGE ON SCHEMA {SCHEMA} TO mandi_readonly")
    for table, cols in owner.execute(
            "SELECT table_name, string_agg(quote_ident(column_name), ', ') "
            "FROM information_schema.column_privileges WHERE grantee = 'mandi_readonly' "
            "AND table_schema = 'public' AND privilege_type = 'SELECT' "
            "AND table_name IN ('market_comparables', 'knowledge_chunks') GROUP BY table_name"):
        owner.execute(f"GRANT SELECT ({cols}) ON {SCHEMA}.{table} TO mandi_readonly")
    owner.execute(f"SET search_path TO {SCHEMA}, public")
    owner.cursor().executemany(
        "INSERT INTO market_comparables (id, make, model, year, price_pkr, city, transmission, "
        "body_type, fuel, mileage_km, is_price_outlier) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, false)",
        [(f"A{i}", *row) for i, row in enumerate(ROWS)])
    owner.commit()
    ik.upsert(owner, ik.all_chunks(), config.embed_model(), config.embed_dim())  # notes, no embeddings

    mp = pytest.MonkeyPatch()
    mp.setattr(market, "connect", lambda: psycopg.connect(
        config.readonly_database_url(), options=f"-c search_path={SCHEMA}"))
    yield owner
    mp.undo()
    owner.rollback()
    owner.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
    owner.commit()
    owner.close()


def afford(**kw):
    return market.get_affordable_models(**kw)


def names(result):
    return [f"{m['make']} {m['model']}" for m in result["models"]]


def by_model(result):
    return {f"{m['make']} {m['model']}": m for m in result["models"]}


# --------------------------------------------------------------------------- budget
def test_budget_keeps_only_models_with_an_affordable_year(db):
    r = afford(budget_max_pkr=45 * L)
    assert r["data_as_of"] == "2025 market snapshot"
    assert set(names(r)) == {"Toyota Corolla", "Honda Civic", "Suzuki Alto", "Changan Alsvin"}
    assert "Toyota Fortuner" not in names(r)   # cheapest year has a median of 100 lakh


def test_picks_the_newest_affordable_year(db):
    m = by_model(afford(budget_max_pkr=45 * L))
    # Corolla: 2019 (median 48) is over budget, 2020 has only 3 listings -> 2018.
    assert m["Toyota Corolla"]["newest_affordable_year"] == 2018
    assert m["Honda Civic"]["newest_affordable_year"] == 2016   # 2017 median 50
    assert m["Suzuki Alto"]["newest_affordable_year"] == 2023


def test_returns_median_and_count_for_that_year(db):
    corolla = by_model(afford(budget_max_pkr=45 * L))["Toyota Corolla"]
    assert corolla["median_pkr"] == 41 * L and corolla["median_lakh"] == 41.0
    assert corolla["listing_count"] == 7
    # An even-sized group: the median is halfway between the middle two (percentile_cont).
    alto = by_model(afford(budget_max_pkr=26 * L))["Suzuki Alto"]
    assert alto["newest_affordable_year"] == 2022
    assert alto["median_pkr"] == 2_525_000 and alto["median_lakh"] == 25.25
    assert alto["listing_count"] == 8


def test_budget_is_inclusive(db):
    # Corolla 2019's median is exactly 48 lakh.
    assert by_model(afford(budget_max_pkr=48 * L))["Toyota Corolla"]["newest_affordable_year"] == 2019


def test_budget_min_excludes_models_that_are_too_cheap(db):
    r = afford(budget_max_pkr=45 * L, budget_min_pkr=35 * L)
    assert set(names(r)) == {"Toyota Corolla", "Honda Civic", "Changan Alsvin"}   # Alto max 30
    assert by_model(r)["Toyota Corolla"]["newest_affordable_year"] == 2018


def test_budget_min_above_max_is_rejected(db):
    with pytest.raises(ToolError, match="budget_min"):
        afford(budget_max_pkr=30 * L, budget_min_pkr=40 * L)


# --------------------------------------------------------------------------- small groups
def test_small_groups_are_ignored(db):
    # Corolla 2020 has a median of 30 lakh, newer and cheaper than anything else, but only
    # 3 listings: it must never be picked.
    r = afford(budget_max_pkr=35 * L)
    corolla = by_model(r).get("Toyota Corolla")
    assert corolla is None or corolla["newest_affordable_year"] != 2020
    assert all(m["listing_count"] >= 5 for m in r["models"])


# --------------------------------------------------------------------------- row filters
def test_city_filter_applies_before_grouping(db):
    r = afford(budget_max_pkr=55 * L, city="karachi")   # case doesn't matter
    assert names(r) == ["Suzuki Alto", "Honda Civic"]   # 8 listings, then 5
    assert by_model(r)["Suzuki Alto"]["newest_affordable_year"] == 2022   # 2023 is in Lahore
    assert by_model(r)["Honda Civic"]["newest_affordable_year"] == 2017


def test_transmission_filter(db):
    manual = by_model(afford(budget_max_pkr=50 * L, transmission="manual"))
    # Manual Corollas: 2019 has none, 2018 only 3 (too few) -> 2017.
    assert manual["Toyota Corolla"]["newest_affordable_year"] == 2017
    automatic = afford(budget_max_pkr=50 * L, transmission="automatic")
    # Automatic Corolla 2018 has only 4 listings; 2019 (6, median 48) fits.
    assert by_model(automatic)["Toyota Corolla"]["newest_affordable_year"] == 2019
    assert "Changan Alsvin" not in names(automatic)


def test_mileage_body_type_and_fuel_filters(db):
    assert names(afford(budget_max_pkr=45 * L, mileage_max=20_000)) == ["Suzuki Alto"]
    assert names(afford(budget_max_pkr=45 * L, body_type="hatchback")) == ["Suzuki Alto"]
    diesel = afford(budget_max_pkr=120 * L, fuel="diesel")
    assert names(diesel) == ["Toyota Fortuner"]
    assert diesel["models"][0]["median_pkr"] == 100 * L


# --------------------------------------------------------------------------- order, limit, notes
def test_sorted_by_listing_count_then_name(db):
    r = afford(budget_max_pkr=45 * L)
    # 7, 6, then a tie at 5 broken by make: Honda before Suzuki.
    assert names(r) == ["Toyota Corolla", "Changan Alsvin", "Honda Civic", "Suzuki Alto"]
    counts = [m["listing_count"] for m in r["models"]]
    assert counts == sorted(counts, reverse=True)


def test_limit(db):
    assert names(afford(budget_max_pkr=45 * L, limit=2)) == ["Toyota Corolla", "Changan Alsvin"]


def test_knowledge_note_flag(db):
    m = by_model(afford(budget_max_pkr=45 * L))
    assert m["Toyota Corolla"]["has_knowledge_note"] is True
    assert m["Suzuki Alto"]["has_knowledge_note"] is True
    assert m["Changan Alsvin"]["has_knowledge_note"] is False


def test_result_shape(db):
    r = afford(budget_max_pkr=45 * L, city="Lahore")
    assert set(r["models"][0]) == {"make", "model", "newest_affordable_year", "median_pkr",
                                   "median_lakh", "listing_count", "has_knowledge_note"}
    assert r["filters"]["budget_max_pkr"] == 45 * L and r["filters"]["city"] == "Lahore"
    json.dumps(r)   # plain JSON types only (no Decimal from percentile_cont)


def test_nothing_affordable_is_not_an_error(db):
    r = afford(budget_max_pkr=10 * L)
    assert r["models"] == [] and r["note"]


# --------------------------------------------------------------------------- read-only role, MCP
def test_runs_as_the_readonly_role_without_eval_labels(db):
    # The fixture connects as mandi_readonly, which can't read is_price_outlier: a query
    # touching it (or SELECT *) would fail. Nothing label-like comes back either.
    r = afford(budget_max_pkr=45 * L)
    assert r["models"]
    assert not any("outlier" in key for m in r["models"] for key in m)


def call_over_mcp(tool, args):
    async def run():
        async with create_connected_server_and_client_session(market.mcp) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            return tools, await client.call_tool(tool, args)
    return anyio.run(run)


def test_over_mcp(db):
    tools, res = call_over_mcp("get_affordable_models", {"budget_max_pkr": 45 * L})
    assert tools["get_affordable_models"].annotations.readOnlyHint is True
    assert "YOU WRITE THIS" not in tools["get_affordable_models"].description
    assert not res.isError, res.content[0].text
    assert len(json.loads(res.content[0].text)["models"]) == 4
    _, bad = call_over_mcp("get_affordable_models", {"budget_max_pkr": 45 * L, "limit": 16})
    assert bad.isError
