"""Quick check of the buyer agent on the requests in evals/datasets/buyer_requests.jsonl.

    python evals/buyer_quick_check.py              # every request
    python evals/buyer_quick_check.py --limit 3    # the first 3 (quota)
    python evals/buyer_quick_check.py --id b002    # one request

Runs the full graph (parse_request, compose_answer and any retries call Gemini, about 2-4
requests each, spaced by MANDI_LLM_RPM) with no user: preferences are neither loaded nor
saved. Needs Postgres and the MCP servers.

Dataset format, one JSON object per line:
    id                 short name, e.g. "b001"
    request            what the user types
    expected_intent    recommend | find_listings | compare | question
    budget_max_pkr     the budget the parser should find, or null
    answer_if_asked    what to answer if the agent asks for a budget; null = it must not ask
    checks             any of "budget_compliance", "citation_coverage", "abstain"
    abstain_topic      (with "abstain") the topic the knowledge base has nothing on
    notes              free text, ignored

Reported per request and in total:
- intent / budget: did parse_request get them right;
- budget compliance: share of recommended models whose median asking price (same make,
  model and model year, with the request's city and transmission filters) is within the
  budget. Queried directly from market_comparables, not through the agent's tools, so the
  check doesn't trust the system under test. A recommendation without a model year is
  checked against the model's newest year with at least 5 listings in budget, if any;
- citation coverage: share of factual sentences (verify_grounding's heuristic, run on the
  final draft) that cite a valid evidence id. An approximation: see nodes.is_factual;
- retries: how many re-drafts the verifier needed (0-2), and whether sentences were stripped;
- abstention: for "abstain" requests, the answer says it couldn't find a reliable source.

A smoke test, not the eval: the full buyer eval (~40 requests, recall@5, groundedness with
an LLM judge, citation correctness) comes in Phase 5.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402

from agents.buyer import nodes  # noqa: E402
from agents.buyer.graph import build_graph  # noqa: E402
from db import config  # noqa: E402

DATASET = ROOT / "evals" / "datasets" / "buyer_requests.jsonl"
ABSTAIN_PHRASES = ("couldn't find a reliable source", "could not find a reliable source",
                   "no reliable source")
MIN_GROUP = 5


def load(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path.name} line {n}: {e}")
    return rows


def median_in_budget(conn, make, model, year, req) -> bool | None:
    """Is the model's median asking price within budget? None if there is no data to say."""
    where = ["lower(make) = lower(%s)", "lower(model) = lower(%s)"]
    params: list = [make, model]
    if req.city:
        where.append("lower(city) = lower(%s)")
        params.append(req.city)
    if req.transmission:
        where.append("transmission = %s")
        params.append(req.transmission)
    if year is not None:
        row = conn.execute(
            "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY price_pkr), count(*) "
            f"FROM market_comparables WHERE {' AND '.join(where)} AND year = %s",
            params + [year]).fetchone()
        return None if not row[1] else row[0] <= req.budget_max_pkr
    row = conn.execute(
        "SELECT min(m) FROM (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY price_pkr) AS m "
        f"FROM market_comparables WHERE {' AND '.join(where)} GROUP BY year "
        "HAVING count(*) >= %s) g", params + [MIN_GROUP]).fetchone()
    return None if row[0] is None else row[0] <= req.budget_max_pkr


async def run_one(graph, case: dict) -> dict:
    config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": None},
              "run_name": "buyer_quick_check", "tags": ["buyer", "eval", case["id"]]}
    out = await graph.ainvoke({"messages": [HumanMessage(case["request"])]}, config)
    asked = 0
    while "__interrupt__" in out:
        asked += 1
        if not case.get("answer_if_asked") or asked > 2:
            return {"error": f"asked: {out['__interrupt__'][0].value['question']}"}
        out = await graph.ainvoke(Command(resume=case["answer_if_asked"]), config)
    return {"state": out, "asked": asked}


def score(case: dict, state: dict, conn) -> dict:
    req, draft = state.get("request"), state.get("draft_answer")
    ev, final = state.get("evidence"), state.get("final_answer") or ""
    checks = set(case.get("checks") or [])
    r = {"intent_ok": req is not None and req.intent == case["expected_intent"],
         "budget_ok": req is not None and req.budget_max_pkr == case.get("budget_max_pkr"),
         "retries": state.get("retries", 0),
         "stripped": nodes.UNVERIFIED_NOTE in final}
    if "citation_coverage" in checks and draft is not None and ev is not None:
        v = nodes.check_grounding(draft, ev, req, case["request"])
        r["citation_coverage"] = v.citation_coverage
    if "budget_compliance" in checks and req is not None and req.budget_max_pkr and draft:
        verdicts = [median_in_budget(conn, m.make, m.model, m.year, req)
                    for m in draft.recommended_models]
        known = [v for v in verdicts if v is not None]
        r["budget_compliance"] = sum(known) / len(known) if known else None
        r["recommended"] = [f"{m.make} {m.model} {m.year or ''}".strip() for m in draft.recommended_models]
    if "abstain" in checks:
        r["abstained"] = any(p in final.lower() for p in ABSTAIN_PHRASES)
    return r


def fmt(x, pct=False) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "NO"
    return f"{x:.0%}" if pct else str(x)


async def main_async(cases: list[dict]) -> None:
    graph = build_graph()
    results = []
    with psycopg.connect(config.readonly_database_url(), connect_timeout=5) as conn:
        for case in cases:
            t0 = time.perf_counter()
            try:
                run = await run_one(graph, case)
            except Exception as e:   # one broken request shouldn't stop the run
                run = {"error": f"{type(e).__name__}: {e}"}
            secs = time.perf_counter() - t0
            if "error" in run:
                print(f"\n[{case['id']}] {case['request']}\n  ERROR {run['error']}")
                results.append({"id": case["id"], "error": run["error"]})
                continue
            r = score(case, run["state"], conn) | {"id": case["id"], "seconds": round(secs, 1)}
            results.append(r)
            print(f"\n[{case['id']}] {case['request']}  ({secs:.0f} s)")
            print(f"  intent {fmt(r['intent_ok'])}, budget {fmt(r['budget_ok'])}, "
                  f"retries {r['retries']}{' (stripped)' if r['stripped'] else ''}"
                  + (f", budget compliance {fmt(r['budget_compliance'], True)} {r['recommended']}"
                     if "budget_compliance" in r else "")
                  + (f", citation coverage {fmt(r['citation_coverage'], True)}"
                     if "citation_coverage" in r else "")
                  + (f", abstained {fmt(r['abstained'])}" if "abstained" in r else ""))
            print("  " + run["state"]["final_answer"].replace("\n", "\n  "))

    ok = [r for r in results if "error" not in r]

    def mean(key):
        vals = [r[key] for r in ok if r.get(key) is not None]
        return statistics.mean(vals) if vals else None

    print("\n" + "=" * 70)
    print(f"Requests: {len(results)} ({len(results) - len(ok)} errors)")
    if ok:
        print(f"Intent correct:        {sum(r['intent_ok'] for r in ok)}/{len(ok)}")
        print(f"Budget parsed right:   {sum(r['budget_ok'] for r in ok)}/{len(ok)}")
        print(f"Budget compliance:     {fmt(mean('budget_compliance'), True)} (mean over requests checked)")
        print(f"Citation coverage:     {fmt(mean('citation_coverage'), True)} (heuristic)")
        abst = [r["abstained"] for r in ok if "abstained" in r]
        print(f"Abstained when needed: {sum(abst)}/{len(abst)}" if abst else "Abstained when needed: -")
        print(f"Verifier retries:      {sum(r['retries'] for r in ok)} in total; "
              f"{sum(r['retries'] > 0 for r in ok)} request(s) needed one; "
              f"{sum(r['stripped'] for r in ok)} stripped")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--limit", type=int, default=None, help="only the first N requests")
    parser.add_argument("--id", action="append", help="only this request id (repeatable)")
    args = parser.parse_args()
    config.load_env()
    cases = load(args.dataset)
    if args.id:
        cases = [c for c in cases if c["id"] in set(args.id)]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit("No requests selected.")
    asyncio.run(main_async(cases))
    return 0


if __name__ == "__main__":
    sys.exit(main())
