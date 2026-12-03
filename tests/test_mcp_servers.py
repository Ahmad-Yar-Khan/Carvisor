"""MCP servers: market, knowledge and users (mcp_servers/).

Tools run against a throwaway `mcp_test` schema with a few hand-made rows, so results don't
depend on the seed. The market and knowledge tools connect as mandi_readonly (migration 008),
with the same column grants as in `public`: a tool that touched an eval label would fail here.
Needs Postgres (migrated through 008); no API key or quota (knowledge search runs text-only).

Run: python -m pytest tests/test_mcp_servers.py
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
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from db import config  # noqa: E402
from mcp_servers.knowledge import server as knowledge  # noqa: E402
from mcp_servers.market import server as market  # noqa: E402
from mcp_servers.users import server as users  # noqa: E402
from rag import ingest_knowledge as ik  # noqa: E402

SCHEMA = "mcp_test"
TABLES = ["listings", "market_comparables", "knowledge_chunks", "users", "saved_reports"]
LISTINGS = [  # id, title, make, model, year, mileage_km, city, transmission, price_pkr, description
    ("ML-T1", "2018 Toyota Corolla GLi", "Toyota", "Corolla", 2018, 60000, "Lahore", "manual", 3_800_000, "first owner, sunroof"),
    ("ML-T2", "2019 Toyota Corolla Altis", "Toyota", "Corolla", 2019, 40000, "Lahore", "automatic", 4_900_000, "bank leased"),
    ("ML-T3", "2017 Honda Civic Oriel", "Honda", "Civic", 2017, 80000, "Karachi", "automatic", 4_500_000, "sunroof"),
]
COMPARABLES = [  # id, year, city, mileage_km, price_pkr, is_price_outlier
    ("C1", 2018, "Lahore", 50000, 4_000_000, False), ("C2", 2018, "Lahore", 70000, 3_900_000, False),
    ("C3", 2017, "Lahore", 60000, 3_700_000, False), ("C4", 2019, "Lahore", 90000, 4_300_000, False),
    ("C5", 2016, "Karachi", 80000, 3_400_000, False), ("C6", 2016, "Karachi", 85000, 3_300_000, False),
    ("C7", 2022, "Karachi", 30000, 9_900_000, True),
]


@pytest.fixture(scope="module")
def test_schema():
    try:
        owner = psycopg.connect(config.database_url(), connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable at DATABASE_URL (docker compose up -d)")
    if not owner.execute("SELECT 1 FROM pg_roles WHERE rolname = 'mandi_readonly'").fetchone():
        owner.close()
        pytest.skip("mandi_readonly role missing (python db/migrate.py)")
    owner.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    owner.execute(f"CREATE SCHEMA {SCHEMA}")
    for t in TABLES:
        owner.execute(f"CREATE TABLE {SCHEMA}.{t} (LIKE public.{t} INCLUDING ALL)")
    # Give the read-only role the same column grants it has in public.
    owner.execute(f"GRANT USAGE ON SCHEMA {SCHEMA} TO mandi_readonly")
    for table, cols in owner.execute(
            "SELECT table_name, string_agg(quote_ident(column_name), ', ') "
            "FROM information_schema.column_privileges WHERE grantee = 'mandi_readonly' "
            "AND table_schema = 'public' AND privilege_type = 'SELECT' GROUP BY table_name").fetchall():
        owner.execute(f"GRANT SELECT ({cols}) ON {SCHEMA}.{table} TO mandi_readonly")
    owner.execute(f"SET search_path TO {SCHEMA}, public")
    owner.execute("INSERT INTO users (id, name, email, city) "
                  "VALUES (1, 'Test User', 'demo.ali@example.com', 'Lahore')")
    owner.cursor().executemany(
        "INSERT INTO listings (id, title, make, model, year, mileage_km, city, transmission, "
        "price_pkr, description, fuel, listed_at) VALUES "
        "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'petrol', '2025-11-01')", LISTINGS)
    owner.cursor().executemany(
        "INSERT INTO market_comparables (id, make, model, year, city, mileage_km, price_pkr, "
        "is_price_outlier, fuel, transmission) VALUES "
        "(%s, 'Toyota', 'Corolla', %s, %s, %s, %s, %s, 'petrol', 'manual')", COMPARABLES)
    owner.commit()
    ik.upsert(owner, ik.all_chunks(), config.embed_model(), config.embed_dim())  # no embeddings

    def as_role(url):
        return lambda: psycopg.connect(url, options=f"-c search_path={SCHEMA}")
    mp = pytest.MonkeyPatch()
    mp.setattr(market, "connect", as_role(config.readonly_database_url()))
    mp.setattr(knowledge, "connect", as_role(config.readonly_database_url()))
    mp.setattr(users, "connect", as_role(config.database_url()))
    yield owner
    mp.undo()
    owner.rollback()
    owner.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
    owner.commit()
    owner.close()


# --------------------------------------------------------------------------- market
def test_search_listings(test_schema):
    r = market.search_listings(make="toyota", city="LAHORE", price_max=4_500_000)
    assert r["data_as_of"] == "2025 market snapshot" and r["total_matches"] == 1
    assert r["listings"] == [{"id": "ML-T1", "title": "2018 Toyota Corolla GLi", "year": 2018,
                              "mileage_km": 60000, "city": "Lahore", "transmission": "manual",
                              "price_pkr": 3_800_000, "price_lakh": 38.0}]
    assert [x["id"] for x in market.search_listings(query="sunroof")["listings"]] == ["ML-T1", "ML-T3"]


def test_get_comparables_widens_step_by_step(test_schema):
    r = market.get_comparables(make="Toyota", model="Corolla", year=2018, mileage_km=60000,
                               city="Lahore")
    # Exact year in Lahore: 2. ±1: 4. ±2: still 4 (no 2016 in Lahore). Without city: 6.
    assert r["widening_steps"] == ["widened model year to ±1", "widened model year to ±2",
                                   "dropped the city filter"]
    assert r["total_matches"] == 6 and "note" not in r
    assert [c["id"] for c in r["comparables"]][:2] == ["C1", "C2"]   # same year, closest mileage
    assert "C7" not in {c["id"] for c in r["comparables"]}          # 2022 is outside ±2
    assert "is_price_outlier" not in r["comparables"][0]


def test_get_price_stats(test_schema):
    r = market.get_price_stats(make="Toyota", model="Corolla", year_min=2016, year_max=2019)
    assert r["count"] == 6 and r["data_as_of"] == "2025 market snapshot"
    assert r["median_pkr"] == 3_800_000 and r["median_lakh"] == 38.0
    assert r["p25_pkr"] == 3_475_000 and r["p75_pkr"] == 3_975_000
    assert r["typical_mileage_km"] == 75_000


# --------------------------------------------------------------------------- knowledge
def test_list_covered_models(test_schema):
    r = knowledge.list_covered_models()
    honda = next(m for m in r["models"] if m["make"] == "Honda")
    assert "Civic" in honda["models"] and len(r["sections"]) == 7


def test_get_note_section(test_schema):
    r = knowledge.get_note_section("honda", "civic", "Ownership")
    assert r["make"] == "Honda" and r["chunks"]
    assert r["chunks"][0]["id"].startswith("car/honda-civic#ownership")
    assert not r["chunks"][0]["content"].startswith("Honda Civic —")   # prefix line stripped


def test_search_car_knowledge(test_schema):
    r = knowledge.search_car_knowledge("parts availability", make="Honda", model="Civic", limit=3)
    assert r["search_mode"] == "text-only"
    top = r["results"][0]
    assert top["section"] == "Ownership" and top["sources"]
    assert set(top["sources"][0]) == {"id", "title", "publisher", "date"}


def test_search_scam_patterns_adds_lookalikes(test_schema):
    r = knowledge.search_scam_patterns("cheap car seller abroad will ship it", limit=3)
    matched = {x["sp_id"] for x in r["results"]}
    covered = {x["sp_id"] for x in r["results"] + r["lookalikes"] if x["id"].endswith("#lookalike")}
    assert "SP-4" in matched and covered == matched   # every matched pattern has its look-alike


# --------------------------------------------------------------------------- users
def test_get_preferences(test_schema):
    assert users.get_preferences(1) == {"user_id": 1, "preferences": {}}


def test_save_preferences_merges(test_schema):
    users.save_preferences(1, users.Preferences(budget_max_pkr=3_500_000, cities=["Lahore"]))
    r = users.save_preferences(1, users.Preferences(transmission="automatic"))
    assert r["preferences"] == {"budget_max_pkr": 3_500_000, "cities": ["Lahore"],
                                "transmission": "automatic"}


def test_save_report(test_schema):
    r = users.save_report(1, "pricing", {"make": "Toyota"}, {"range_lakh": [36, 40]})
    row = test_schema.execute("SELECT user_id, kind, output FROM saved_reports WHERE id = %s",
                              (r["report_id"],)).fetchone()
    assert row == (1, "pricing", {"range_lakh": [36, 40]})


# --------------------------------------------------------------------------- MCP clients
def call_over_mcp(server, tool, args):
    """List the tools and call one through a real MCP client session (in memory)."""
    async def run():
        async with create_connected_server_and_client_session(server) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            return tools, await client.call_tool(tool, args)
    return anyio.run(run)


def test_market_over_mcp(test_schema):
    tools, res = call_over_mcp(market.mcp, "get_price_stats", {"make": "Toyota", "model": "Corolla"})
    assert set(tools) == {"search_listings", "get_comparables", "get_price_stats"}
    assert all(t.annotations.readOnlyHint is True for t in tools.values())
    assert not res.isError and json.loads(res.content[0].text)["count"] == 7
    # A bad argument comes back as a short message, not a stack trace.
    _, bad = call_over_mcp(market.mcp, "search_listings", {"limit": 50})
    assert bad.isError and "Traceback" not in bad.content[0].text


def test_knowledge_over_mcp(test_schema):
    tools, res = call_over_mcp(knowledge.mcp, "search_scam_patterns", {"query": "token money"})
    assert set(tools) == {"list_covered_models", "get_note_section", "search_car_knowledge",
                          "search_scam_patterns"}
    assert all(t.annotations.readOnlyHint is True for t in tools.values())
    assert not res.isError and json.loads(res.content[0].text)["results"]


def test_users_over_mcp(test_schema):
    tools, res = call_over_mcp(users.mcp, "get_preferences", {"user_id": 999})
    assert {n: t.annotations.readOnlyHint for n, t in tools.items()} == {
        "get_preferences": True, "save_preferences": False, "save_report": False}
    assert res.isError and res.content[0].text.endswith("No user with id 999.")


# --------------------------------------------------------------------------- read-only role
def test_readonly_role_cannot_read_price_outlier_label():
    try:
        ro = psycopg.connect(config.readonly_database_url(), connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("cannot connect as mandi_readonly (Postgres down or migration 008 not applied)")
    with ro:
        assert ro.execute("SELECT count(price_pkr) FROM market_comparables").fetchone()[0] >= 0
        ro.rollback()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            ro.execute("SELECT is_price_outlier FROM market_comparables LIMIT 1")
