"""The pricing graph end to end, with your three functions, the LLM and MCP replaced by fakes.

This tests the plumbing: wiring, the interrupt-and-resume loop, routing, report building,
the number-grounding check and saving. It passes before you write anything, and should
keep passing after (it never calls your code).

Run: python -m pytest tests/test_graph.py -q
"""

import re
import statistics

import pytest
from langgraph.types import Command

from agents.common import mcp_client
from agents.pricing import nodes
from agents.pricing.graph import build_graph
from agents.pricing.schemas import CarSpecs, PriceRange
from pricing_helpers import TEN, FakeLLM, run


def fake_parse(text):
    """A regex 'LLM': understands just enough of the inputs used below."""
    corolla = "corolla" in text.lower()
    year = re.search(r"\b(?:19|20)\d{2}\b", text)
    km = re.search(r"(\d[\d,]*)\s*km", text)
    return CarSpecs(make="Toyota" if corolla else None, model="Corolla" if corolla else None,
                    year=int(year.group()) if year else None,
                    mileage_km=int(km.group(1).replace(",", "")) if km else None,
                    city="Lahore" if "lahore" in text.lower() else None)


@pytest.fixture
def world(monkeypatch):
    """Fakes for everything outside the graph. Tests change the attributes to steer them."""
    class World:
        comparables, relaxations = TEN, []
        save_error = None
        llm = FakeLLM()
        parses = computes = 0
        tool_calls = []

    async def parse_specs(s):
        World.parses += 1
        return {"specs": fake_parse(s["user_input"])}

    async def fetch_comparables(s):
        return {"comparables": World.comparables, "relaxations": World.relaxations}

    def compute_price_range(comparables, specs, relaxations=None):
        World.computes += 1
        prices = sorted(c["price_pkr"] for c in comparables)
        return PriceRange(low_pkr=prices[0], mid_pkr=int(statistics.median(prices)),
                          high_pkr=prices[-1], confidence="medium",
                          n_comparables=len(prices), relaxations=list(relaxations or []))

    async def call_tool(server, tool, args):
        World.tool_calls.append((server, tool, args))
        if World.save_error:
            raise mcp_client.MCPToolError(World.save_error)
        return {"report_id": 42}

    World.tool_calls = []
    monkeypatch.setattr(nodes, "parse_specs", parse_specs)
    monkeypatch.setattr(nodes, "fetch_comparables", fetch_comparables)
    monkeypatch.setattr(nodes, "compute_price_range", compute_price_range)
    monkeypatch.setattr(nodes, "get_llm", lambda: World.llm)
    monkeypatch.setattr(mcp_client, "call_tool", call_tool)
    return World


def config(user_id=1, thread="t-1"):
    return {"configurable": {"thread_id": thread, "user_id": user_id}}


def price(world, text, user_id=1):
    return run(build_graph().ainvoke({"user_input": text}, config(user_id)))


# =========================================================================== runs
def test_full_run_without_questions(world):
    result = price(world, "2018 Corolla GLi 85000 km Lahore")
    assert "__interrupt__" not in result
    assert world.parses == 1 and world.computes == 1
    report = result["report"]
    assert "PKR 30 lakh to 66 lakh (most likely 48 lakh), based on 2025 market data" in report
    assert "Confidence: medium (10 comparables)" in report
    assert "Comparables used: 10 (the 5 closest shown):" in report
    assert report.count("\n  - ") == nodes.REPORT_COMPARABLES
    assert "Why this price:\n" + world.llm.text in report
    assert "2025 PakWheels market snapshot, not live ads" in report
    assert result["report_id"] == 42


def test_interrupt_and_resume(world):
    graph = build_graph()
    result = run(graph.ainvoke({"user_input": "2018 Corolla Lahore"}, config()))

    # Paused inside check_missing; the payload is what the CLI shows the user.
    (pause,) = result["__interrupt__"]
    assert pause.value["missing_fields"] == ["mileage_km"]
    assert "mileage" in pause.value["question"]
    assert "report" not in result

    # The checkpointer saved where we stopped.
    assert graph.get_state(config()).next == ("check_missing",)

    # Resume on the same thread: the answer is appended and the whole text parsed again.
    result = run(graph.ainvoke(Command(resume="85,000 km"), config()))
    assert "__interrupt__" not in result
    assert world.parses == 2
    assert result["user_input"] == "2018 Corolla Lahore\n85,000 km"
    assert result["specs"].mileage_km == 85000     # a Pydantic object survived the checkpoint
    assert result["missing_fields"] == []
    assert result["report_id"] == 42


def test_keeps_asking_until_everything_is_there(world):
    graph = build_graph()
    result = run(graph.ainvoke({"user_input": "a corolla"}, config()))
    assert result["__interrupt__"][0].value["missing_fields"] == ["year", "mileage_km"]
    result = run(graph.ainvoke(Command(resume="2017"), config()))
    assert result["__interrupt__"][0].value["missing_fields"] == ["mileage_km"]
    result = run(graph.ainvoke(Command(resume="120000 km"), config()))
    assert (result["specs"].year, result["specs"].mileage_km) == (2017, 120000)
    assert world.parses == 3


def test_threads_are_independent(world):
    """Two conversations on one graph: the checkpointer keys state by thread_id."""
    graph = build_graph()
    run(graph.ainvoke({"user_input": "2018 Corolla Lahore"}, config(thread="a")))
    other = run(graph.ainvoke({"user_input": "2016 Corolla 90000 km"}, config(thread="b")))
    assert other["specs"].year == 2016 and "__interrupt__" not in other
    assert graph.get_state(config(thread="a")).next == ("check_missing",)


def test_no_comparables_skips_compute(world):
    world.comparables = []
    result = price(world, "2018 Corolla 85000 km")
    assert world.computes == 0 and world.llm.calls == []
    assert result.get("price_range") is None
    assert "No comparable cars" in result["report"]


def test_relaxations_shown_in_report(world):
    world.relaxations = ["widened model year to ±1"]
    result = price(world, "2018 Corolla 85000 km")
    assert "search widened model year to ±1" in result["report"]


# =========================================================================== report numbers
def test_report_llm_payload(world):
    price(world, "2018 Corolla 85000 km")
    ((_, prompt), (_, payload)) = world.llm.calls[0]
    assert "Never calculate anything" in prompt
    for expected in ('"most_likely": "48 lakh"', '"age_years": 7', '"n_comparables": 10',
                     "based on 2025 market data"):
        assert expected in payload
    assert '"C1"' not in payload     # internal ids are not sent to the LLM


def test_grounded_paragraph_is_kept(world):
    world.llm.text = ("At 85,000 km this car sits between the 75600 km and 106,000 km "
                      "comparables, so 48 lakh is the most likely price.")
    world.comparables = (TEN[:5] + [dict(TEN[5], mileage_km=75600), dict(TEN[6], mileage_km=106000)]
                         + TEN[7:])
    result = price(world, "2018 Corolla 85000 km")
    assert world.llm.text in result["report"]


def test_ungrounded_number_replaces_paragraph(world):
    world.llm.text = "The average comparable sells for 44.2 lakh, so this is fair."   # 44.2 invented
    result = price(world, "2018 Corolla 85000 km")
    assert "44.2" not in result["report"]
    assert "computed from the 10 comparable cars listed above" in result["report"]


def test_numbers_in():
    assert nodes.numbers_in("85,000 km, 43.95 lakh, model year ±1, in 2018.") == \
        {85000.0, 43.95, 1.0, 2018.0}
    assert nodes.ungrounded_numbers("48 lakh, 85,000 km", '{"m": "48 lakh", "km": 85000}') == set()
    assert nodes.ungrounded_numbers("44 lakh", '{"m": "43.95 lakh"}') == {44.0}


def test_lakh_formatting():
    assert nodes.lakh(4_350_000) == "43.5 lakh"
    assert nodes.lakh(4_000_000) == "40 lakh"
    assert nodes.lakh(4_395_000) == "43.95 lakh"


# =========================================================================== saving
def test_report_saved_through_users_server(world):
    price(world, "2018 Corolla 85000 km Lahore", user_id=2)
    ((server, tool, args),) = world.tool_calls
    assert (server, tool) == ("users", "save_report")
    assert args["user_id"] == 2 and args["kind"] == "pricing"
    assert args["output"]["comparable_ids"] == [c["id"] for c in TEN]
    assert args["output"]["price_range"]["n_comparables"] == 10
    assert args["input"]["specs"]["year"] == 2018


def test_no_user_id_means_not_saved(world):
    result = price(world, "2018 Corolla 85000 km", user_id=None)
    assert result["report_id"] is None and world.tool_calls == []


def test_save_failure_keeps_the_report(world):
    world.save_error = "No user with id 9."
    result = price(world, "2018 Corolla 85000 km", user_id=9)
    assert result["report_id"] is None and "Why this price:" in result["report"]


# =========================================================================== schemas
def test_car_specs_missing():
    assert CarSpecs().missing() == ["make", "model", "year", "mileage_km"]
    assert CarSpecs(make="Toyota", model="Corolla", year=2018).missing() == ["mileage_km"]


def test_car_specs_rejects_impossible_values():
    for bad in ({"year": 2031}, {"mileage_km": -5}, {"transmission": "cvt"}):
        with pytest.raises(ValueError):
            CarSpecs(**bad)
