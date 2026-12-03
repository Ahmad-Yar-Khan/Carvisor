"""Mandi AI - seed the database: demo users, snapshot listings and market comparables.

Reads   data/processed/active_listings.parquet   (with descriptions merged in)
        data/processed/market_data.parquet
        data/processed/eval_holdout.parquet       (IDs only, to prove none are loaded)

Usage
    python data/seed.py --reset              # drop all tables, migrate, load, embed
    python data/seed.py --skip-embeddings    # load data only
    python data/seed.py --limit 200          # quick run: 200 listings + comparables for their models
    python data/seed.py --as-of 2025-12-31   # end of the listing-date window (default: snapshot end)

Listings are a read-only 2025 snapshot, owned by this script: re-seeding refreshes every
listing column from the data files but keeps the embedding columns (data/embed.py re-embeds a
row only when its embedding text changes). Without --reset the script is idempotent.

Demo users get the first three addresses on DEMO_EMAIL_ALLOWLIST (see .env.example).
eval_holdout is never loaded; is_price_outlier and dedup_group_id are never written to listings.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from db import config, migrate  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
ACTIVE_PATH = PROCESSED / "active_listings.parquet"
MARKET_PATH = PROCESSED / "market_data.parquet"
HOLDOUT_PATH = PROCESSED / "eval_holdout.parquet"

SEED = 42
SNAPSHOT_END = date(config.PRICE_DATE_YEAR, 12, 31)   # listing dates fall in the window before this
LISTING_WINDOW_DAYS = 60
MARKET_BATCH = 5_000

# Fake demo users (name, city). Emails come from DEMO_EMAIL_ALLOWLIST.
DEMO_USERS = [("Ali Raza", "Lahore"), ("Sana Malik", "Karachi"), ("Bilal Ahmed", "Islamabad")]

# Columns copied from the parquet files. Labels (is_price_outlier, dedup_group_id) are
# deliberately absent from LISTING_COLS.
CAR_COLS = ["make", "model", "variant", "year", "mileage_km", "engine_cc", "battery_kwh", "fuel",
            "transmission", "assembly", "body_type", "color_base", "features", "registered_in",
            "city", "price_pkr", "is_mileage_suspect"]
LISTING_COLS = ["id", "title", "description", "description_source", *CAR_COLS, "color_raw", "listed_at"]
MARKET_COLS = ["id", *CAR_COLS, "is_price_outlier"]
USER_COLS = ["id", "name", "email", "city", "created_at"]
FORBIDDEN_LISTING_COLS = {"is_price_outlier", "dedup_group_id"}


# --------------------------------------------------------------------------- helpers
def _none(v):
    """pandas/numpy scalar -> plain Python value, NA -> None."""
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def make_title(row: dict) -> str:
    parts = [row["year"], row["make"], row["model"], row.get("variant")]
    return " ".join(str(p) for p in parts if p not in (None, ""))


# --------------------------------------------------------------------------- rows
def demo_users(emails: list[str], as_of: datetime) -> list[dict]:
    """The demo users, with the first len(DEMO_USERS) allowlisted emails."""
    if len(emails) < len(DEMO_USERS):
        raise SystemExit(f"DEMO_EMAIL_ALLOWLIST needs at least {len(DEMO_USERS)} addresses, "
                         f"got {len(emails)}")
    return [{"id": i, "name": name, "email": email, "city": city, "created_at": as_of}
            for i, ((name, city), email) in enumerate(zip(DEMO_USERS, emails), 1)]


def listed_at(listing_id: str, as_of: datetime) -> datetime:
    """A date in the LISTING_WINDOW_DAYS before as_of, fixed per listing (so --limit runs
    give the same dates as full runs)."""
    rng = random.Random(f"{SEED}:listed_at:{listing_id}")
    return as_of - timedelta(seconds=rng.uniform(3600, LISTING_WINDOW_DAYS * 86400))


def listing_rows(listings: pd.DataFrame, as_of: datetime) -> list[dict]:
    rows = []
    for rec in listings.sort_values("listing_id").to_dict("records"):
        r = {k: _none(v) for k, v in rec.items() if k != "features"}
        r["features"] = [str(x) for x in rec["features"]] if rec["features"] is not None else []
        rows.append({
            **{c: r.get(c) for c in CAR_COLS},
            "id": r["listing_id"], "title": make_title(r),
            "description": r.get("description"),
            "description_source": r.get("description_source") or ("synthetic" if r.get("description") else None),
            "color_raw": r.get("color_raw"), "listed_at": listed_at(r["listing_id"], as_of),
        })
    return rows


def market_rows(market: pd.DataFrame) -> list[tuple]:
    out = []
    for rec in market.to_dict("records"):
        r = {k: _none(v) for k, v in rec.items() if k != "features"}
        r["features"] = [str(x) for x in rec["features"]] if rec["features"] is not None else []
        r["id"] = r["listing_id"]
        out.append(tuple(r.get(c) for c in MARKET_COLS))
    return out


# --------------------------------------------------------------------------- database writes
def _upsert_sql(table: str, cols: list[str], update: list[str] | None) -> str:
    placeholders = ", ".join(f"%({c})s" for c in cols)
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) ON CONFLICT (id) "
    if not update:
        return sql + "DO NOTHING"
    return sql + "DO UPDATE SET " + ", ".join(f"{c} = EXCLUDED.{c}" for c in update)


def _sync_sequence(cur, table: str) -> None:
    cur.execute(f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                f"GREATEST((SELECT max(id) FROM {table}), 1))")


def write_users(cur, users: list[dict]) -> None:
    cur.executemany(_upsert_sql("users", USER_COLS, ["name", "email", "city"]), users)
    _sync_sequence(cur, "users")


def write_listings(cur, rows: list[dict]) -> None:
    # Every listing column is refreshed; the embedding columns are not in LISTING_COLS, so
    # existing embeddings are kept.
    cur.executemany(_upsert_sql("listings", LISTING_COLS, [c for c in LISTING_COLS if c != "id"]), rows)


def write_market(cur, rows: list[tuple], batch: int = MARKET_BATCH, prune: bool = False) -> int:
    """Upsert market comparables. With prune=True (full runs only), rows no longer in the
    data file are deleted, e.g. after preprocessing drops junk rows. Returns rows deleted."""
    cols = ", ".join(MARKET_COLS)
    types = ["text", "text", "text", "text", "smallint", "integer", "integer", "real", "text",
             "text", "text", "text", "text", "text[]", "text", "text", "bigint", "boolean", "boolean"]
    assert len(types) == len(MARKET_COLS)
    cur.execute("CREATE TEMP TABLE IF NOT EXISTS market_stage (LIKE market_comparables) ON COMMIT DROP")
    cur.execute("CREATE TEMP TABLE IF NOT EXISTS market_seen (id text PRIMARY KEY) ON COMMIT DROP")
    for start in range(0, len(rows), batch):
        cur.execute("TRUNCATE market_stage")
        with cur.copy(f"COPY market_stage ({cols}) FROM STDIN") as cp:
            cp.set_types(types)
            for row in rows[start:start + batch]:
                cp.write_row(row)
        update = ", ".join(f"{c} = EXCLUDED.{c}" for c in MARKET_COLS if c != "id")
        cur.execute(f"INSERT INTO market_comparables ({cols}) SELECT {cols} FROM market_stage "
                    f"ON CONFLICT (id) DO UPDATE SET {update}")
        cur.execute("INSERT INTO market_seen SELECT id FROM market_stage ON CONFLICT DO NOTHING")
        print(f"  market_comparables: {min(start + batch, len(rows)):,} / {len(rows):,}", flush=True)
    if not prune:
        return 0
    cur.execute("DELETE FROM market_comparables m WHERE NOT EXISTS "
                "(SELECT 1 FROM market_seen s WHERE s.id = m.id)")
    return cur.rowcount


# --------------------------------------------------------------------------- main
def load_frames(limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    for p in (ACTIVE_PATH, MARKET_PATH, HOLDOUT_PATH):
        if not p.exists():
            raise SystemExit(f"{p.relative_to(PROJECT_ROOT)} not found: run python data/preprocess.py "
                             "and python data/generate_descriptions.py --merge-only first")
    active = pd.read_parquet(ACTIVE_PATH).sort_values("listing_id").reset_index(drop=True)
    market = pd.read_parquet(MARKET_PATH)
    holdout_ids = set(pd.read_parquet(HOLDOUT_PATH, columns=["listing_id"])["listing_id"])
    leaked = holdout_ids & (set(active["listing_id"]) | set(market["listing_id"]))
    if leaked:
        raise SystemExit(f"refusing to seed: {len(leaked)} eval_holdout IDs appear in the input files")
    if "description" not in active or active["description"].isna().any():
        missing = int(active["description"].isna().sum()) if "description" in active else len(active)
        print(f"warning: {missing} active listings have no description "
              "(run python data/generate_descriptions.py --merge-only)", file=sys.stderr)
    if limit is not None:
        active = active.head(limit)
        keys = set(zip(active["make"], active["model"]))
        market = market[[k in keys for k in zip(market["make"], market["model"])]]
    return active, market.sort_values("listing_id").reset_index(drop=True)


def parse_as_of(value: str | None) -> datetime:
    d = date.fromisoformat(value) if value else SNAPSHOT_END
    return datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone.utc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed the Mandi AI database.")
    parser.add_argument("--reset", action="store_true", help="drop all tables and re-run migrations first")
    parser.add_argument("--skip-embeddings", action="store_true", help="don't run data/embed.py afterwards")
    parser.add_argument("--limit", type=int, help="load only this many active listings")
    parser.add_argument("--as-of", help=f"end of the listing-date window, YYYY-MM-DD (default {SNAPSHOT_END})")
    args = parser.parse_args(argv)

    as_of = parse_as_of(args.as_of)
    active, market = load_frames(args.limit)
    users = demo_users(config.demo_emails(), as_of)
    listings = listing_rows(active, as_of)
    assert not FORBIDDEN_LISTING_COLS & set(listings[0]), "label columns must not reach listings"

    with migrate.connect() as conn:
        if args.reset:
            migrate.reset(conn)
            print("dropped all tables")
        migrate.migrate(conn)
        with conn.transaction(), conn.cursor() as cur:
            write_users(cur, users)
            write_listings(cur, listings)
            pruned = write_market(cur, market_rows(market), prune=args.limit is None)
        print(f"seeded (listing dates up to {as_of.date()}): {len(users)} demo users; "
              f"{len(listings):,} listings; {len(market):,} market comparables"
              + (f" ({pruned:,} stale comparables removed)" if pruned else ""))

    if args.skip_embeddings:
        print("skipping embeddings (run python data/embed.py)")
        return 0
    import embed  # data/embed.py, same directory
    return embed.main([])


if __name__ == "__main__":
    sys.exit(main())
