"""Quick check of the pricing agent on a few eval_holdout cars, against a median baseline.

    python evals/pricing_quick_check.py              # 10 cars, seed 42
    python evals/pricing_quick_check.py --limit 3    # fewer cars (quota)
    python evals/pricing_quick_check.py --seed 7     # a different sample

For each car the agent gets only a text description (year, make, model, variant, mileage,
city, transmission), like a seller would type it. It never sees the price. The full graph
runs: parse_specs (LLM) -> ... -> write_report (LLM), so each car costs 2 Gemini requests,
spaced by MANDI_LLM_RPM. Reports are not saved.

Printed per car: the real price, the agent's range, whether the real price is inside it,
and the baseline: the median price of the same make + model + year in market_comparables.
The summary compares the agent's "most likely" price with the baseline by absolute error.

This is a smoke test, not the eval: 10 cars say little. The full pricing eval (all 496
holdout cars, plus a harder slice) comes in Phase 5 under evals/.

No eval leakage: the holdout is read from its parquet file by this script only; it is not
in any table, and the agent reaches market data only through the market MCP server.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
import uuid
from pathlib import Path

import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agents.pricing.graph import build_graph  # noqa: E402
from db import config  # noqa: E402

HOLDOUT = ROOT / "data" / "processed" / "eval_holdout.parquet"
DEFAULT_N = 10
DEFAULT_SEED = 42


def describe(row) -> str:
    """The seller's message for one holdout car. Price and labels are never included."""
    name = " ".join(str(p) for p in (row.year, row.make, row.model, row.variant) if pd.notna(p))
    return f"{name}, {row.mileage_km} km, {row.city}, {row.transmission}"


def baseline_median(conn, make: str, model: str, year: int) -> int | None:
    """Median price of the same make + model + year in market_comparables (None if no rows).

    Queried directly, not through the agent's tools, so the baseline doesn't depend on the
    system it is compared with. Uses the read-only role, which can't see eval labels."""
    row = conn.execute(
        "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY price_pkr) FROM market_comparables "
        "WHERE lower(make) = lower(%s) AND lower(model) = lower(%s) AND year = %s",
        (make, model, int(year))).fetchone()
    return None if row[0] is None else round(row[0])


async def price_car(graph, text: str) -> dict:
    """Run the agent on one description. Never asks a question: a holdout row has every
    required field, so an interrupt means parse_specs missed something."""
    cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": None},
           "run_name": "pricing_quick_check", "tags": ["pricing", "quick_check"]}
    try:
        result = await graph.ainvoke({"user_input": text}, cfg)
    except NotImplementedError as e:
        raise SystemExit(f"Not written yet: {e}")
    except Exception as e:   # one bad car shouldn't stop the run
        return {"error": f"{type(e).__name__}: {e}"}
    if "__interrupt__" in result:
        missing = result["__interrupt__"][0].value["missing_fields"]
        return {"error": f"parse_specs missed {', '.join(missing)}"}
    if result.get("price_range") is None:
        return {"error": "no comparables"}
    return {"range": result["price_range"]}


def lakh(pkr) -> str:
    return "-" if pkr is None else f"{pkr / 100_000:.1f}"


async def main_async(n: int, seed: int) -> None:
    holdout = pd.read_parquet(HOLDOUT)
    sample = holdout.sample(n=min(n, len(holdout)), random_state=seed)
    graph = build_graph()

    print(f"Pricing quick check: {len(sample)} of {len(holdout)} holdout cars, seed {seed}. "
          f"Prices in lakh, {config.PRICE_BASIS}.\n")
    header = f"{'car':<46} {'real':>6}  {'agent range (mid)':<22} {'in?':<4} {'conf':<6} {'base':>6}"
    print(header)
    print("-" * len(header))

    rows = []
    with psycopg.connect(config.readonly_database_url(), connect_timeout=5) as conn:
        for car in sample.itertuples():
            text = describe(car)
            base = baseline_median(conn, car.make, car.model, car.year)
            t0 = time.monotonic()
            out = await price_car(graph, text)
            secs = time.monotonic() - t0
            real = int(car.price_pkr)
            label = text if len(text) <= 46 else text[:43] + "..."
            if "error" in out:
                print(f"{label:<46} {lakh(real):>6}  {out['error']:<33} {lakh(base):>6}")
                rows.append({"real": real, "base": base, "pr": None})
                continue
            pr = out["range"]
            inside = pr.low_pkr <= real <= pr.high_pkr
            rng = f"{lakh(pr.low_pkr)}-{lakh(pr.high_pkr)} ({lakh(pr.mid_pkr)})"
            print(f"{label:<46} {lakh(real):>6}  {rng:<22} {'yes' if inside else 'NO':<4} "
                  f"{pr.confidence:<6} {lakh(base):>6}   [{secs:.0f}s]")
            rows.append({"real": real, "base": base, "pr": pr, "inside": inside})

    priced = [r for r in rows if r["pr"] is not None]
    print()
    print(f"Priced: {len(priced)}/{len(rows)}")
    if not priced:
        return
    print(f"Real price inside the agent's range: {sum(r['inside'] for r in priced)}/{len(priced)}")
    both = [r for r in priced if r["base"] is not None]
    if both:
        mae_agent = statistics.mean(abs(r["pr"].mid_pkr - r["real"]) for r in both)
        mae_base = statistics.mean(abs(r["base"] - r["real"]) for r in both)
        print(f"Mean absolute error on the {len(both)} cars with a baseline: "
              f"agent mid {lakh(mae_agent)} lakh, baseline median {lakh(mae_base)} lakh")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, default=DEFAULT_N, help=f"cars to check (default {DEFAULT_N})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"sampling seed (default {DEFAULT_SEED})")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    config.load_env()
    if not HOLDOUT.exists():
        raise SystemExit(f"{HOLDOUT} not found; run data/preprocess.py first.")
    asyncio.run(main_async(args.limit, args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
