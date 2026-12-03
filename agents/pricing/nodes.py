"""The pricing graph's nodes, plus the routers its conditional edges use.

A node takes the current state and returns a dict with only the keys it changed. Nodes are
async because MCP calls and LLM calls are I/O. A pure function like compute_price_range
doesn't need to be async.

    parse_specs        YOU WRITE THIS   text -> CarSpecs (LLM, structured output)
    check_missing      written          ask the user for missing fields (interrupt)
    fetch_comparables  YOU WRITE THIS   market MCP server -> comparables
    compute_range      wrapper written; compute_price_range YOU WRITE THIS (pure Python)
    write_report       written          deterministic numbers + LLM-written reasoning
    save_report        written          users MCP server -> saved_reports row
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from agents.pricing import mcp_client
from agents.pricing.llm import get_llm
from agents.pricing.schemas import REQUIRED_FIELDS, CarSpecs, PriceRange
from agents.pricing.state import PricingState
from db.config import PRICE_BASIS, car_age

log = logging.getLogger("mandi.pricing")

FIELD_LABELS = {"make": "make (e.g. Toyota)", "model": "model (e.g. Corolla)",
                "year": "model year", "mileage_km": "mileage in km"}
REPORT_COMPARABLES = 5   # comparables listed in the report (all returned ones go into the maths)


# =========================================================================== 1. parse_specs
PARSE_SYSTEM_PROMPT = """\
TODO (YOU WRITE THIS): the instructions for turning the user's message into CarSpecs.
"""


async def parse_specs(state: PricingState) -> dict[str, Any]:
    """YOU WRITE THIS. Turn state["user_input"] into a CarSpecs and return {"specs": specs}.

    Hints:
    - get_llm().with_structured_output(CarSpecs) gives you a runnable that returns a
      validated CarSpecs object instead of text.
    - Call it with .ainvoke([("system", PARSE_SYSTEM_PROMPT), ("human", user_input)]).
    - Write PARSE_SYSTEM_PROMPT above. Keep it short. Things it should cover:
        * Input may be English, Urdu (script) or Roman Urdu mixed with English:
          "2018 ki Corolla GLi, 85 hazar chali hai, Lahore", "85k km", "1.2 lakh km"
          (= 120,000 km; 1 lakh = 100,000).
        * Never guess year or mileage: if not stated, leave them None. check_missing will
          ask. Filling in the make from an unambiguous model ("Corolla" -> Toyota) is fine,
          because that's a fact, not a guess.
        * Normalise transmission to "automatic" / "manual" ("auto", "stick", "manual gear").
        * Cities in their usual English spelling ("Lhr" -> "Lahore", "Isb" -> "Islamabad").
    - user_input may contain several lines: check_missing appends the user's answers to
      follow-up questions ("...\\n85000 km"). Treat it all as one description of one car.
    - Look at the Field descriptions in schemas.py: they are sent to the LLM too.
    - with_structured_output can return None if the model's reply doesn't fit the schema.
      Decide what to do then (an empty CarSpecs() is a reasonable fallback: check_missing
      will ask for everything).
    - Test it: python -m pytest tests/test_parse_specs.py                   (fake LLM, no quota)
               python -m pytest tests/test_parse_specs.py -m integration    (3 real Gemini calls)
      Then try the CLI with Urdu, mixed and incomplete inputs, and look at the trace in
      LangSmith to see the exact prompt and schema Gemini received.
    """
    raise NotImplementedError("parse_specs: YOU WRITE THIS (see its docstring in agents/pricing/nodes.py)")


# =========================================================================== 2. check_missing
def check_missing(state: PricingState) -> dict[str, Any]:
    """Pause the graph and ask the user for any required field parse_specs couldn't find.

    How interrupt() works: the first time this node runs with something missing,
    interrupt(payload) stops the graph and the caller receives the payload (our question).
    The checkpointer saves the state. When the caller resumes with
    Command(resume="85000 km"), this node runs AGAIN FROM THE TOP, and this time
    interrupt() returns "85000 km" instead of pausing. So everything before interrupt()
    must be safe to run twice: no tool calls, no writes.

    We don't parse the answer here. We append it to user_input and let the router send the
    graph back to parse_specs, so turning words into specs stays in exactly one node.
    """
    specs = state.get("specs")
    missing = specs.missing() if specs else list(REQUIRED_FIELDS)
    if not missing:
        return {"missing_fields": []}

    answer = interrupt({
        "question": "To price the car I still need its "
                    + ", ".join(FIELD_LABELS[f] for f in missing) + ".",
        "missing_fields": missing,
    })
    return {
        "user_input": f"{state['user_input']}\n{str(answer).strip()}",
        "missing_fields": missing,   # non-empty: tells route_after_check to re-parse
    }


def route_after_check(state: PricingState) -> Literal["parse_specs", "fetch_comparables"]:
    """Conditional edge after check_missing. missing_fields is non-empty only if we just
    asked the user and merged their answer, so the input must be parsed again."""
    return "parse_specs" if state.get("missing_fields") else "fetch_comparables"


# =========================================================================== 3. fetch_comparables
async def fetch_comparables(state: PricingState) -> dict[str, Any]:
    """YOU WRITE THIS. Get comparables for state["specs"] from the market MCP server.

    Return {"comparables": [...], "relaxations": [...]}.

    Hints:
    - await mcp_client.call_tool("market", "get_comparables", {...}) returns a dict.
      Arguments: make, model, year (required); mileage_km, city, transmission (optional);
      limit (1-10, default 10). call_tool drops None values, so you can pass optional
      CarSpecs fields straight through. The variant is not a tool argument: the tool
      matches on model, and each comparable carries its own "variant".
    - The result looks like:
        {"data_as_of": "2025 market snapshot",
         "widening_steps": ["widened model year to ±1", ...],   # [] if the exact search was enough
         "total_matches": 18,
         "comparables": [{"id", "variant", "year", "mileage_km", "city", "registered_in",
                          "transmission", "price_pkr", "price_lakh"}, ...],   # closest first
         "note": "Only 3 comparable(s) found ..."}             # only when fewer than 5
      Store widening_steps as "relaxations".
    - "No comparables" is NOT an error: for an unknown model or a rare car the tool returns
      comparables=[] plus the note. Return the empty list; the graph's router then skips
      compute_range and write_report explains that there wasn't enough data. (Try it:
      python -m agents.pricing.cli "2018 Toyota Zzz 50000 km".)
    - Real errors (bad arguments, database down) raise mcp_client.MCPToolError with a
      one-line reason. Letting it propagate is fine: the CLI prints the reason.
    - Test it: python -m pytest tests/test_fetch_comparables.py
    """
    raise NotImplementedError("fetch_comparables: YOU WRITE THIS (see its docstring in agents/pricing/nodes.py)")


def route_after_fetch(state: PricingState) -> Literal["compute_range", "write_report"]:
    """Conditional edge after fetch_comparables: no comparables means no maths to do."""
    return "compute_range" if state.get("comparables") else "write_report"


# =========================================================================== 4. compute_range
def compute_price_range(comparables: list[dict[str, Any]], specs: CarSpecs,
                        relaxations: list[str] | None = None) -> PriceRange:
    """YOU WRITE THIS. Pure Python, no LLM, no I/O: the same input always gives the same output.

    comparables: the rows from get_comparables (each has "price_pkr", "mileage_km",
    "year", "variant", ...), never empty here (the router skips this node when it is).
    relaxations: the search's widening steps, possibly empty.

    Start simple:
    - mid  = median of the comparables' price_pkr
    - low  = 25th percentile, high = 75th percentile (the middle half of the market).
      statistics.quantiles(prices, n=4, method="inclusive") gives [p25, median, p75] and
      matches Postgres percentile_cont and numpy's default. It needs at least 2 prices,
      so handle a single comparable yourself.
    - Round to whole rupees (or to the nearest 10,000: prices are quoted in lakh anyway).
    - confidence from the number of comparables: >= 15 high, 5-14 medium, < 5 low;
      then one level lower if relaxations is non-empty (high -> medium, medium -> low,
      low stays low).
    - n_comparables = len(comparables); relaxations = list(relaxations or []).
    - Keep low <= mid <= high.

    Note: get_comparables returns at most 10 rows (limit=10), so with the thresholds above
    "high" can never happen yet. Decide whether to raise the limit in fetch_comparables,
    use the tool's total_matches, or change the thresholds, and say why in
    docs/decisions.md.

    Optional later: adjust mid for mileage (this car vs the comparables' median mileage),
    or weight comparables by closeness. Measure each change on eval_holdout against the
    median baseline before keeping it.

    Test it: python -m pytest tests/test_compute_range.py
    """
    raise NotImplementedError("compute_price_range: YOU WRITE THIS (see its docstring in agents/pricing/nodes.py)")


def compute_range(state: PricingState) -> dict[str, Any]:
    """Node wrapper: the graph passes state, the pure function gets plain arguments."""
    return {"price_range": compute_price_range(
        state["comparables"], state["specs"], state.get("relaxations") or [])}


# =========================================================================== 5. write_report
REPORT_SYSTEM_PROMPT = """\
You explain a used-car price estimate for a seller or buyer in Pakistan.
You get JSON with the car's specs, a price range that has already been computed, the
comparable cars it was computed from, and how the comparable search was widened
(relaxations). Write 3-5 plain sentences explaining the range: how this car's year,
mileage, variant, city and transmission compare with the comparables.

Numbers (the most important rules):
- Every number you write must appear in the JSON. You may only add thousands separators
  (75600 -> 75,600) and units (km, lakh).
- Never calculate anything: no averages, sums, differences, percentages, rounding, counts
  or new min/max ranges. Never state a different price or range.
- Write numbers in full: "85,000 km", not "85k"; "43.95 lakh", not "44 lakh".
- Use no prices, facts or figures from outside the JSON.

Also:
- If relaxations is not empty, say how the search was widened and that this lowers
  confidence. If confidence is low, say the estimate is rough.
- Say that the prices come from the 2025 market snapshot, not live ads.
- No headings, no bullet points, no markdown.
"""

# One number in text: "85,000", "43.95", "2018". Commas inside are thousands separators.
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    """Every number written in text, as floats: '85,000 km' and '85000' both give 85000.0."""
    found = set()
    for raw in NUMBER.findall(text):
        digits = raw.rstrip(",").replace(",", "")
        if digits:
            found.add(float(digits))
    return found


def ungrounded_numbers(text: str, source: str) -> set[float]:
    """Numbers in text that appear nowhere in source. An empty set means grounded."""
    return numbers_in(text) - numbers_in(source)


def lakh(pkr: int | float) -> str:
    """4_350_000 -> '43.5 lakh'."""
    return f"{pkr / 100_000:.2f}".rstrip("0").rstrip(".") + " lakh"


def describe_car(specs: CarSpecs) -> str:
    parts = [" ".join(str(p) for p in (specs.year, specs.make, specs.model, specs.variant) if p)]
    if specs.mileage_km is not None:
        parts.append(f"{specs.mileage_km:,} km")
    parts += [p for p in (specs.city, specs.transmission) if p]
    return ", ".join(parts)


def render_numbers(specs: CarSpecs, pr: PriceRange, comparables: list[dict[str, Any]]) -> str:
    """The factual part of the report, built in code so no LLM can change a number."""
    lines = [
        f"Pricing report: {describe_car(specs)}",
        f"Price range: PKR {lakh(pr.low_pkr)} to {lakh(pr.high_pkr)} "
        f"(most likely {lakh(pr.mid_pkr)}), {PRICE_BASIS}",
        f"Confidence: {pr.confidence} ({pr.n_comparables} comparable"
        f"{'' if pr.n_comparables == 1 else 's'}"
        + (f"; search {'; '.join(pr.relaxations)}" if pr.relaxations else "") + ")",
        "",
        f"Comparables used: {len(comparables)}"
        + (f" (the {REPORT_COMPARABLES} closest shown)" if len(comparables) > REPORT_COMPARABLES
           else "") + ":",
    ]
    for c in comparables[:REPORT_COMPARABLES]:
        lines.append(f"  - {c['year']} {c.get('variant') or ''} | {c['mileage_km']:,} km | "
                     f"{c['city']} | {c.get('transmission') or '?'} | PKR {lakh(c['price_pkr'])}")
    return "\n".join(lines)


async def write_report(state: PricingState) -> dict[str, Any]:
    """Build the report: numbers rendered by code, reasoning written by the LLM.

    "Every number in the report comes from the input" is enforced twice:
    1. The range, confidence, relaxations and comparables are rendered by code
       (render_numbers), so the LLM never writes them.
    2. The LLM's paragraph is checked: if it contains any number that isn't in the JSON it
       was given (a recalculated average, a rounded price, a remembered market fact), the
       paragraph is replaced with a plain sentence and a warning is logged.
    """
    specs, pr = state["specs"], state.get("price_range")
    comparables = state.get("comparables") or []
    if pr is None:   # route_after_fetch skipped compute_range: no comparables at all
        return {"report": (
            f"Pricing report: {describe_car(specs)}\n"
            "No comparable cars in the 2025 market data, even after widening the search "
            "(model year ±2, and all cities if a city was given). Check the make and model "
            "spelling. Mandi AI can't give a price without comparables.")}

    payload = {
        "car": specs.model_dump(exclude_none=True) | (
            {"age_years": car_age(specs.year)} if specs.year else {}),
        "price_range_lakh": {"low": lakh(pr.low_pkr), "most_likely": lakh(pr.mid_pkr),
                             "high": lakh(pr.high_pkr)},
        "confidence": pr.confidence,
        "n_comparables": pr.n_comparables,
        "relaxations": pr.relaxations,
        "price_basis": PRICE_BASIS,
        "comparables": [{k: c.get(k) for k in ("variant", "year", "mileage_km", "city",
                                               "registered_in", "transmission", "price_lakh")}
                        for c in comparables],
    }
    source = json.dumps(payload, ensure_ascii=False)
    reply = await get_llm().ainvoke([("system", REPORT_SYSTEM_PROMPT), ("human", source)])
    reasoning = reply.text.strip()
    if bad := ungrounded_numbers(reasoning, source):
        log.warning("report LLM wrote numbers not in its input %s; using the fallback text",
                    sorted(bad))
        reasoning = (f"The range is computed from the {pr.n_comparables} comparable cars "
                     f"listed above, from the 2025 market data.")
    report = (render_numbers(specs, pr, comparables) + "\n\nWhy this price:\n" + reasoning
              + "\n\nNote: estimated from a 2025 PakWheels market snapshot, not live ads.")
    return {"report": report}


# =========================================================================== 6. save_report
async def save_report(state: PricingState, config: RunnableConfig) -> dict[str, Any]:
    """Save the finished report to the user's history through the users MCP server.

    The user id comes from the run's config, not the state: it is who is asking, not part of
    the car. Callers pass config={"configurable": {"thread_id": ..., "user_id": 1}}.
    LangGraph passes the config to any node with a `config` parameter.

    Saving is a low-risk write (no approval needed, CLAUDE.md). If it fails, the user still
    gets the report: we log the error and return report_id=None.
    """
    user_id = (config.get("configurable") or {}).get("user_id")
    if user_id is None:
        return {"report_id": None}
    specs, pr = state["specs"], state.get("price_range")
    try:
        result = await mcp_client.call_tool("users", "save_report", {
            "user_id": user_id,
            "kind": "pricing",
            "input": {"user_input": state["user_input"], "specs": specs.model_dump()},
            "output": {
                "price_range": pr.model_dump() if pr else None,
                "comparable_ids": [c["id"] for c in state.get("comparables") or []],
                "report": state["report"],
                "price_basis": PRICE_BASIS,
            },
        })
    except mcp_client.MCPToolError as e:
        log.warning("could not save the pricing report: %s", e)
        return {"report_id": None}
    return {"report_id": result["report_id"]}
