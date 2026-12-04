"""Pricing agent on the whole eval_holdout, without the LLM, against a median baseline.

    python evals/pricing_holdout.py                 # all 496 cars, both configs
    python evals/pricing_holdout.py --limit 50      # a seeded sample, for a quick run
    python evals/pricing_holdout.py --out results.csv   # also write one row per car and config

What runs: the real fetch_comparables node and compute_price_range, with specs built
straight from each holdout row (so parsing errors can't mix into the pricing score, and no
Gemini quota is used). The market tool is called in-process instead of over MCP stdio:
same function, same read-only database role, about 100x faster. The holdout price is never
passed in.

Configs: "variant" passes the row's variant to get_comparables; "no_variant" leaves it out
(the behaviour before D49). Add a config by adding a (name, specs-builder) pair to CONFIGS.

Baseline: the median price of the same make + model + year in market_comparables, queried
directly so it doesn't depend on the system under test.

Metrics (on the cars each config could price):
    MAPE         mean absolute % error of the "most likely" price; MAE is dominated by
                 expensive cars, so % error is the headline number
    median APE   the typical car's % error
    in range     % of real prices inside [low, high]; the range is the comparables'
                 25th-75th percentile, so about 50% is expected, not a failure
    width        mean (high - low) / mid
    wins/losses  % of cars where the agent's mid is closer / further than the baseline
                 median by more than 10,000 PKR (the rest are ties)

No eval leakage: the holdout is read from its parquet file by this script only. Labels
(is_price_outlier) are used here to slice results, never passed to the agent. The current
holdout has no price outliers (D34), so that slice is shown only if some appear.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agents.common import mcp_client  # noqa: E402
from agents.pricing import nodes  # noqa: E402
from agents.pricing.schemas import CarSpecs  # noqa: E402
from db import config  # noqa: E402
from mcp_servers.market import server as market  # noqa: E402

HOLDOUT = ROOT / "data" / "processed" / "eval_holdout.parquet"
DEFAULT_SEED = 42
OLD_AGE = 15          # "old car" slice: 15+ years old at the 2025 price date
RARE_ROWS = 50        # "rare model" slice: fewer market rows than this for the make + model


def value(x):
    return None if pd.isna(x) else x


def specs_with_variant(row) -> CarSpecs:
    return CarSpecs(make=row.make, model=row.model, variant=value(row.variant),
                    year=int(row.year), mileage_km=int(row.mileage_km), city=value(row.city),
                    transmission=value(row.transmission))


def specs_without_variant(row) -> CarSpecs:
    return specs_with_variant(row).model_copy(update={"variant": None})


CONFIGS: list[tuple[str, Callable[[Any], CarSpecs]]] = [
    ("variant", specs_with_variant),
    ("no_variant", specs_without_variant),
]


async def call_in_process(server: str, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Stands in for mcp_client.call_tool: the same tool function, without the stdio hop."""
    if (server, tool) != ("market", "get_comparables"):
        raise ValueError(f"unexpected tool call {server}.{tool}")
    return market.get_comparables(**{k: v for k, v in args.items() if v is not None})


def market_stats(conn) -> tuple[dict, dict]:
    """Baseline medians per (make, model, year) and market row counts per (make, model)."""
    medians = {(mk, md, yr): round(p) for mk, md, yr, p in conn.execute(
        "SELECT lower(make), lower(model), year, "
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY price_pkr) "
        "FROM market_comparables GROUP BY 1, 2, 3")}
    counts = {(mk, md): n for mk, md, n in conn.execute(
        "SELECT lower(make), lower(model), count(*) FROM market_comparables GROUP BY 1, 2")}
    return medians, counts


async def price_one(specs: CarSpecs) -> dict[str, Any]:
    fetched = await nodes.fetch_comparables({"specs": specs})
    if not fetched["comparables"]:
        return {"error": "no comparables"}
    pr = nodes.compute_price_range(fetched["comparables"], specs, fetched["relaxations"])
    return {"low": pr.low_pkr, "mid": pr.mid_pkr, "high": pr.high_pkr,
            "confidence": pr.confidence, "n": pr.n_comparables,
            "steps": "; ".join(pr.relaxations)}


def summarise(rows: list[dict]) -> dict[str, Any]:
    priced = [r for r in rows if "mid" in r]
    if not priced:
        return {"priced": f"0/{len(rows)}"}
    ape = [abs(r["mid"] - r["real"]) / r["real"] for r in priced]
    out = {
        "priced": f"{len(priced)}/{len(rows)}",
        "MAPE": statistics.mean(ape),
        "median APE": statistics.median(ape),
        "MAE lakh": statistics.mean(abs(r["mid"] - r["real"]) for r in priced) / 100_000,
        "in range": statistics.mean(r["low"] <= r["real"] <= r["high"] for r in priced),
        "width": statistics.mean((r["high"] - r["low"]) / r["mid"] for r in priced if r["mid"]),
    }
    both = [r for r in priced if r["base"] is not None]
    if both:
        out["base MAPE"] = statistics.mean(abs(r["base"] - r["real"]) / r["real"] for r in both)
        gap = [abs(r["base"] - r["real"]) - abs(r["mid"] - r["real"]) for r in both]
        out["wins"] = statistics.mean(g > TIE_PKR for g in gap)
        out["losses"] = statistics.mean(g < -TIE_PKR for g in gap)
    return out


TIE_PKR = 10_000   # agent and baseline within this of each other: a tie (prices are rounded)
COLUMNS = ["priced", "MAPE", "median APE", "MAE lakh", "in range", "width", "base MAPE",
           "wins", "losses"]
PERCENT = {"MAPE", "median APE", "in range", "width", "base MAPE", "wins", "losses"}


def print_table(title: str, groups: list[tuple[str, list[dict]]]) -> None:
    print(f"\n{title}")
    head = f"  {'':<26}" + "".join(f"{c:>12}" for c in COLUMNS)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for name, rows in groups:
        s = summarise(rows)
        cells = []
        for c in COLUMNS:
            v = s.get(c)
            cells.append("-" if v is None else f"{v:.1%}" if c in PERCENT
                         else f"{v:.2f}" if isinstance(v, float) else str(v))
        print(f"  {name:<26}" + "".join(f"{x:>12}" for x in cells))


async def main_async(limit: int | None, seed: int, out: Path | None) -> None:
    holdout = pd.read_parquet(HOLDOUT)
    if limit:
        holdout = holdout.sample(n=min(limit, len(holdout)), random_state=seed)
    mcp_client.call_tool = call_in_process   # this process only; the agent code is unchanged

    with psycopg.connect(config.readonly_database_url(), connect_timeout=5) as conn:
        medians, counts = market_stats(conn)

    results: dict[str, list[dict]] = {name: [] for name, _ in CONFIGS}
    t0 = time.monotonic()
    for row in holdout.itertuples():
        base = medians.get((row.make.lower(), row.model.lower(), int(row.year)))
        tags = {
            "old": config.car_age(int(row.year)) >= OLD_AGE,
            "rare": counts.get((row.make.lower(), row.model.lower()), 0) < RARE_ROWS,
            "imported": row.assembly == "imported",
            "outlier": bool(row.is_price_outlier),
        }
        for name, build in CONFIGS:
            try:
                priced = await price_one(build(row))
            except Exception as e:   # one bad row shouldn't stop the run
                priced = {"error": f"{type(e).__name__}: {e}"}
            results[name].append({"id": row.listing_id, "car": f"{row.year} {row.make} "
                                  f"{row.model} {value(row.variant) or ''}".strip(),
                                  "real": int(row.price_pkr), "base": base, **tags, **priced})
    secs = time.monotonic() - t0

    print(f"Pricing holdout: {len(holdout)} cars, {config.PRICE_BASIS}. "
          f"No LLM: specs come from each row. {secs:.0f}s.")
    print("MAPE = mean absolute % error of the mid price; 'in range' near 50% is expected "
          "(25th-75th percentile range).")

    print_table("All cars", [(name, rows) for name, rows in results.items()])
    first = CONFIGS[0][0]
    rows = results[first]
    outlier_slices = [("price outliers (label)", [r for r in rows if r["outlier"]]),
                      ("not price outliers", [r for r in rows if not r["outlier"]])]
    print_table(f"Slices ({first})", (outlier_slices if any(r["outlier"] for r in rows) else []) + [
        (f"old ({OLD_AGE}+ years)", [r for r in rows if r["old"]]),
        (f"rare model (<{RARE_ROWS} rows)", [r for r in rows if r["rare"]]),
        ("imported", [r for r in rows if r["imported"]]),
        ("local", [r for r in rows if not r["imported"]]),
    ])
    print_table(f"By confidence ({first})", [
        (level, [r for r in rows if r.get("confidence") == level])
        for level in ("high", "medium", "low")])

    errors: dict[str, int] = {}
    for name, rs in results.items():
        for r in rs:
            if "error" in r:
                errors[f"{name}: {r['error']}"] = errors.get(f"{name}: {r['error']}", 0) + 1
    if errors:
        print("\nNot priced:")
        for msg, n in sorted(errors.items(), key=lambda kv: -kv[1]):
            print(f"  {n:>4}  {msg}")

    if out:
        fields = ["config", "id", "car", "real", "base", "low", "mid", "high", "confidence", "n",
                  "steps", "error", "old", "rare", "imported", "outlier"]
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for name, rs in results.items():
                for r in rs:
                    w.writerow({"config": name, **r})
        print(f"\nPer-car results: {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, help="price a seeded sample of this many cars")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sampling seed for --limit")
    parser.add_argument("--out", type=Path, help="write one CSV row per car and config")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    config.load_env()
    if not HOLDOUT.exists():
        raise SystemExit(f"{HOLDOUT} not found; run data/preprocess.py first.")
    asyncio.run(main_async(args.limit, args.seed, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
