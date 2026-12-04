"""fetch_comparables (agents/pricing/nodes.py): specs -> comparables via the market MCP server.

The MCP call is faked, so these need no database. (tests/test_mcp_client.py checks the
real server over stdio.)

Run: python -m pytest tests/test_fetch_comparables.py -q
"""

import pytest

from agents.common import mcp_client
from agents.pricing import nodes
from agents.pricing.schemas import CarSpecs
from pricing_helpers import COROLLA, TEN, run

WIDENED = ["widened model year to ±1"]


@pytest.fixture
def market(monkeypatch):
    """Fake call_tool: records calls and returns whatever `market.reply` holds."""
    class Market:
        calls = []
        reply = {"data_as_of": "2025 market snapshot", "widening_steps": WIDENED,
                 "total_matches": 10, "comparables": TEN}

    async def call_tool(server, tool, args):
        Market.calls.append((server, tool, args))
        return Market.reply

    Market.calls = []
    monkeypatch.setattr(mcp_client, "call_tool", call_tool)
    return Market


def test_calls_get_comparables_with_the_specs(market):
    run(nodes.fetch_comparables({"specs": COROLLA}))
    ((server, tool, args),) = market.calls
    assert (server, tool) == ("market", "get_comparables")
    assert (args["make"], args["model"], args["year"]) == ("Toyota", "Corolla", 2018)
    assert args.get("mileage_km") == 85000, "pass the mileage: the tool sorts by closest mileage"
    assert args.get("city") == "Lahore" and args.get("transmission") == "manual"
    assert args.get("variant") == "GLi", "pass the variant: it moves the price the most"


def test_stores_comparables_and_relaxations(market):
    out = run(nodes.fetch_comparables({"specs": COROLLA}))
    assert out["comparables"] == TEN
    assert out["relaxations"] == WIDENED, "store the tool's widening_steps as relaxations"


def test_optional_fields_may_be_missing(market):
    specs = CarSpecs(make="Toyota", model="Corolla", year=2018, mileage_km=85000)
    run(nodes.fetch_comparables({"specs": specs}))
    ((_, _, args),) = market.calls
    assert args.get("city") is None and args.get("transmission") is None
    assert args.get("variant") is None


def test_no_comparables_is_not_an_error(market):
    market.reply = {"data_as_of": "2025 market snapshot",
                    "widening_steps": WIDENED + ["widened model year to ±2"],
                    "total_matches": 0, "comparables": [],
                    "note": "Only 0 comparable(s) found even after widening; ..."}
    out = run(nodes.fetch_comparables({"specs": COROLLA}))
    assert out["comparables"] == []
    assert nodes.route_after_fetch(out) == "write_report"
