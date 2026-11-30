"""Mandi AI - seed the database with fake users, active listings and market comparables.

Reads   data/processed/active_listings.parquet   (with descriptions merged in)
        data/processed/market_data.parquet
        data/processed/descriptions.jsonl         (seller style: private / dealer)
        data/processed/eval_holdout.parquet       (IDs only, to prove none are loaded)

Usage
    python data/seed.py --reset              # drop all tables, migrate, load, embed
    python data/seed.py --skip-embeddings    # load data only
    python data/seed.py --limit 200          # quick run: 200 listings + comparables for their models
    python data/seed.py --as-of 2026-12-01   # reference date for created_at (default: today)

Without --reset the script is idempotent: pending migrations are applied, seeded rows are
inserted or refreshed by their fixed IDs, and rows created later by the app are left alone.
Everything random comes from a fixed seed, so the same data and --as-of give the same rows.

Users, names and phone numbers are fake. Phones use 039x prefixes, which no Pakistani
mobile operator uses. eval_holdout is never loaded; is_price_outlier and dedup_group_id are
never written to listings.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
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
DESCRIPTIONS_PATH = PROCESSED / "descriptions.jsonl"

SEED = 42
TARGET_SELLERS = 500
N_BUYERS = 200
BAD_HISTORY_SHARE = 0.05
DEALER_LOAD = 8            # dealer-style listings per dealer account
LISTING_WINDOW_DAYS = 60
N_THREADS = 50
MARKET_BATCH = 5_000

# Columns copied from the parquet files. Labels (is_price_outlier, dedup_group_id) are
# deliberately absent from LISTING_COLS.
CAR_COLS = ["make", "model", "variant", "year", "mileage_km", "engine_cc", "battery_kwh", "fuel",
            "transmission", "assembly", "body_type", "color_base", "features", "registered_in",
            "city", "price_pkr", "is_mileage_suspect"]
LISTING_COLS = ["id", "seller_id", "title", "description", "description_source", *CAR_COLS,
                "color_raw", "status", "created_at", "updated_at"]
MARKET_COLS = ["id", *CAR_COLS, "is_price_outlier"]
FORBIDDEN_LISTING_COLS = {"is_price_outlier", "dedup_group_id"}

MALE_FIRST = [
    "Muhammad Ali", "Ahmed", "Usman", "Bilal", "Hamza", "Hassan", "Hussain", "Imran", "Kamran",
    "Faisal", "Asad", "Zeeshan", "Waqas", "Adnan", "Shahid", "Tariq", "Junaid", "Fahad", "Saad",
    "Omar", "Abdullah", "Talha", "Umair", "Danish", "Rizwan", "Naveed", "Nadeem", "Salman",
    "Shoaib", "Arslan", "Haris", "Zain", "Yasir", "Asim", "Atif", "Babar", "Farhan", "Ghulam Abbas",
    "Irfan", "Jawad", "Khurram", "Mohsin", "Noman", "Qasim", "Rashid", "Sajid", "Sohail", "Waseem",
    "Zubair", "Aamir", "Ehsan", "Haider", "Kashif", "Mubashir", "Nasir", "Owais", "Raheel",
    "Shahzad", "Tahir", "Uzair", "Muhammad Usman", "Muhammad Bilal", "Abdul Rehman", "Sher Ali",
]
FEMALE_FIRST = [
    "Ayesha", "Fatima", "Sana", "Hira", "Maryam", "Zainab", "Amna", "Mehwish", "Nida", "Saima",
    "Rabia", "Sadia", "Iqra", "Mahnoor", "Anam", "Bushra", "Farah", "Khadija", "Laiba", "Sidra",
    "Uzma", "Zara", "Hina", "Komal", "Noor",
]
SURNAMES = [
    "Khan", "Ahmed", "Malik", "Butt", "Chaudhry", "Qureshi", "Sheikh", "Shah", "Hussain", "Raza",
    "Iqbal", "Akhtar", "Javed", "Mirza", "Abbasi", "Siddiqui", "Awan", "Rana", "Bhatti", "Gondal",
    "Cheema", "Warraich", "Niazi", "Afridi", "Yousafzai", "Baloch", "Memon", "Soomro", "Jatoi",
    "Rajput", "Ansari", "Hashmi", "Zaidi", "Rizvi", "Kazmi", "Gillani", "Durrani", "Khattak",
    "Marwat", "Bangash", "Mughal", "Sethi", "Lodhi", "Tareen", "Kakar", "Abro", "Jamali", "Laghari",
]
DEALER_PREFIX = [
    "Al-Madina", "Al-Rehman", "Al-Habib", "Friends", "Pak", "Star", "Royal", "Prime", "Capital",
    "Crown", "Elite", "National", "Metro", "Galaxy", "Al-Noor", "Madni", "Bismillah", "Hamdan",
    "City", "Highway", "Sky", "Classic", "United", "Faisal", "Ittefaq",
]
DEALER_SUFFIX = ["Motors", "Autos", "Car Showroom", "Auto Traders", "Car Centre", "Motor Mart"]
MODERATORS = [("Sara Qureshi", "Lahore"), ("Bilal Siddiqui", "Karachi"), ("Hamza Abbasi", "Islamabad")]


# --------------------------------------------------------------------------- helpers
def _rng(purpose: str) -> random.Random:
    return random.Random(f"{SEED}:{purpose}")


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


def load_seller_styles(path: Path = DESCRIPTIONS_PATH) -> dict[str, str]:
    """listing_id -> 'private' | 'dealer' from the description cache (last line wins)."""
    styles: dict[str, str] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    styles[rec["listing_id"]] = rec.get("seller", "private")
    return styles


# --------------------------------------------------------------------------- users
@dataclass
class User:
    id: int
    name: str
    phone: str
    city: str
    role: str
    seller_type: str | None
    created_at: datetime
    account_age_days: int
    bad_history: bool = False
    listings: list[str] = field(default_factory=list)


class PhoneBook:
    """Unique fake mobile numbers in the unallocated 039x range, e.g. 0394-5170283."""

    def __init__(self, rng: random.Random):
        self.rng, self.used = rng, set()

    def new(self) -> str:
        while True:
            num = f"039{self.rng.randint(0, 9)}-{self.rng.randint(0, 9_999_999):07d}"
            if num not in self.used:
                self.used.add(num)
                return num


def person_name(rng: random.Random, female_share: float) -> str:
    first = rng.choice(FEMALE_FIRST if rng.random() < female_share else MALE_FIRST)
    return f"{first} {rng.choice(SURNAMES)}"


def dealer_name(rng: random.Random, city: str) -> str:
    name = f"{rng.choice(DEALER_PREFIX)} {rng.choice(DEALER_SUFFIX)}"
    return name if rng.random() < 0.6 else f"{name} {city}"


def plan_sellers(listings: pd.DataFrame, styles: dict[str, str],
                 target: int = TARGET_SELLERS) -> dict[str, dict[str, int]]:
    """Number of dealer and private sellers per city.

    Dealers get ~DEALER_LOAD dealer-style listings each. The private load is chosen so the
    total is as close to `target` as possible; every city with listings gets at least one
    seller of each style it needs.
    """
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"dealer": 0, "private": 0})
    for lid, city in zip(listings["listing_id"], listings["city"]):
        counts[city][styles.get(lid, "private")] += 1
    dealers = {c: math.ceil(v["dealer"] / DEALER_LOAD) for c, v in counts.items()}

    def privates(load: float) -> dict[str, int]:
        return {c: (max(1, round(v["private"] / load)) if v["private"] else 0)
                for c, v in counts.items()}

    best, best_gap = None, None
    for step in range(10, 400):          # private load 1.0 .. 40.0 listings per seller
        p = privates(step / 10)
        gap = abs(sum(dealers.values()) + sum(p.values()) - target)
        if best_gap is None or gap < best_gap:
            best, best_gap = p, gap
    return {c: {"dealer": dealers[c], "private": best[c]} for c in sorted(counts)}


def build_users(listings: pd.DataFrame, styles: dict[str, str], as_of: datetime,
                target_sellers: int = TARGET_SELLERS) -> tuple[list[User], dict[str, int]]:
    """Create sellers, buyers and moderators, and assign every listing to a seller in its city.

    Returns (users, listing_id -> seller_id).
    """
    rng = _rng("users")
    phones = PhoneBook(_rng("phones"))
    plan = plan_sellers(listings, styles, target_sellers)
    by_city_style: dict[tuple[str, str], list[str]] = defaultdict(list)
    for lid, city in sorted(zip(listings["listing_id"], listings["city"])):
        by_city_style[(city, styles.get(lid, "private"))].append(lid)

    users: list[User] = []
    assignment: dict[str, int] = {}

    def add(name, city, role, seller_type, age_days) -> User:
        created = as_of - timedelta(days=age_days, hours=rng.randint(0, 23), minutes=rng.randint(0, 59))
        u = User(len(users) + 1, name, phones.new(), city, role, seller_type, created, age_days)
        users.append(u)
        return u

    for city, need in plan.items():
        for style in ("dealer", "private"):
            group = []
            for _ in range(need[style]):
                if style == "dealer":
                    group.append(add(dealer_name(rng, city), city, "seller", "dealer",
                                     rng.randint(365, 3000)))
                else:
                    group.append(add(person_name(rng, 0.12), city, "seller", "private",
                                     rng.randint(LISTING_WINDOW_DAYS + 1, 2500)))
            lids = by_city_style.get((city, style), [])
            rng.shuffle(lids)
            # Everyone gets one listing; the rest are spread with a mild skew (some sellers
            # are busier, but no private seller ends up looking like a showroom).
            weights = [min(rng.paretovariate(2.0), 4.0) for _ in group]
            for i, lid in enumerate(lids):
                seller = group[i] if i < len(group) else rng.choices(group, weights)[0]
                seller.listings.append(lid)
                assignment[lid] = seller.id

    # ~5% of sellers get a bad history: a very new account, prior reports, or both.
    privates = [u for u in users if u.seller_type == "private"]
    n_bad = round(BAD_HISTORY_SHARE * sum(u.role == "seller" for u in users))
    for i, u in enumerate(sorted(rng.sample(privates, n_bad), key=lambda u: u.id)):
        u.bad_history = True
        if i % 2 == 0:  # half of them are brand-new accounts
            u.account_age_days = rng.randint(0, 6)
            u.created_at = as_of - timedelta(days=u.account_age_days, hours=rng.randint(1, 20))

    cities = list(listings["city"])
    for _ in range(N_BUYERS):
        add(person_name(rng, 0.25), rng.choice(cities), "buyer", None, rng.randint(1, 2000))
    for name, city in MODERATORS:
        add(name, city, "moderator", None, rng.randint(400, 900))
    return users, assignment


# --------------------------------------------------------------------------- listings
def listing_rows(listings: pd.DataFrame, users: list[User], assignment: dict[str, int],
                 as_of: datetime) -> list[dict]:
    rng = _rng("listing_dates")
    by_id = {u.id: u for u in users}
    window_start = as_of - timedelta(days=LISTING_WINDOW_DAYS)
    rows = []
    for rec in listings.sort_values("listing_id").to_dict("records"):
        r = {k: _none(v) for k, v in rec.items() if k != "features"}
        r["features"] = [str(x) for x in rec["features"]] if rec["features"] is not None else []
        seller = by_id[assignment[r["listing_id"]]]
        start = max(window_start, seller.created_at)
        span = max((as_of - start).total_seconds() - 3600, 60)
        created = start + timedelta(seconds=rng.uniform(0, span))
        rows.append({
            **{c: r.get(c) for c in CAR_COLS},
            "id": r["listing_id"], "seller_id": seller.id, "title": make_title(r),
            "description": r.get("description"),
            "description_source": r.get("description_source") or ("synthetic" if r.get("description") else None),
            "color_raw": r.get("color_raw"), "status": "active",
            "created_at": created, "updated_at": created,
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


# --------------------------------------------------------------------------- messages, reports
THREADS = {
    "english": {
        "open": ("Hi, is the {short} still available?", "Yes, it's available."),
        "extra": [
            ("What's your final price?", "{price} lakh is already fair, but I can do {lower} lakh for a serious buyer."),
            ("Can I come and see it on {day}?", "Sure, {day} works. Send me a message here when you're close."),
            ("Has it been in any accident?", "No accidents. You're welcome to get it inspected."),
            ("Are the documents complete?", "Yes, all documents are complete."),
            ("How is the fuel average?", "It gives a decent average for its engine, about what you'd expect."),
        ],
        "close": ["Thanks, I'll get back to you.", "Okay, see you then.", "Thanks!"],
    },
    "roman_urdu": {
        "open": ("Assalam o alaikum, {short} abhi available hai?", "Walaikum assalam, ji available hai."),
        "extra": [
            ("Last kitne tak karenge?", "{lower} lakh last hai, is se kam nahi hoga."),
            ("{day} ko gari dekhne aa sakta hoon?", "Ji zaroor, {day} ko aa jayen."),
            ("Koi accident to nahi hua?", "Nahi bhai, koi accident nahi. Aap check karwa lein."),
            ("Token tax paid hai?", "Ji bilkul, documents clear hain."),
            ("Average kitni deti hai?", "Average theek hai, engine ke hisaab se."),
        ],
        "close": ["Theek hai, main bata deta hoon.", "Ok, phir milte hain.", "Shukriya!"],
    },
}
DAYS = ["Saturday", "Sunday", "Friday", "kal", "Monday"]

REPORT_TEMPLATES = [
    ("advance_payment", "Seller asked for an advance payment before showing the car."),
    ("suspected_scam", "Price looks too low and the seller avoided meeting in person."),
    ("wrong_details", "Mileage in the ad doesn't match what the seller told me on chat."),
    ("off_platform_contact", "Seller kept asking me to continue on WhatsApp."),
    ("suspected_scam", "Same car seems to be posted by someone else in another city."),
]


def _lakh(pkr: int) -> str:
    v = pkr / 100_000
    return f"{v:.0f}" if v >= 100 or v == int(v) else f"{v:.1f}"


def build_messages(listings: list[dict], users: list[User], as_of: datetime) -> list[dict]:
    rng = _rng("messages")
    buyers = [u for u in users if u.role == "buyer"]
    buyers_by_city = defaultdict(list)
    for b in buyers:
        buyers_by_city[b.city].append(b)
    candidates = [l for l in listings if l["created_at"] < as_of - timedelta(hours=6)]
    picked = sorted(rng.sample(candidates, min(N_THREADS, len(candidates))), key=lambda l: l["id"])
    msgs = []
    for listing in picked:
        local = buyers_by_city.get(listing["city"])
        buyer = rng.choice(local) if local and rng.random() < 0.7 else rng.choice(buyers)
        lang = "english" if rng.random() < 0.45 else "roman_urdu"
        t = THREADS[lang]
        fmt = {"short": f"{listing['make']} {listing['model']}", "price": _lakh(listing["price_pkr"]),
               "lower": _lakh(round(listing["price_pkr"] * rng.uniform(0.95, 0.98), -4)),
               "day": rng.choice(DAYS)}
        turns = [t["open"], *rng.sample(t["extra"], rng.randint(0, 2))]
        lines = []
        for q, a in turns:
            lines += [(buyer.id, listing["seller_id"], q), (listing["seller_id"], buyer.id, a)]
        if rng.random() < 0.5:
            lines.append((buyer.id, listing["seller_id"], rng.choice(t["close"])))
        ts = listing["created_at"] + timedelta(minutes=rng.randint(30, 4 * 24 * 60))
        for sender, recipient, body in lines:
            ts = min(ts, as_of - timedelta(minutes=1))
            msgs.append({"listing_id": listing["id"], "sender_id": sender, "recipient_id": recipient,
                         "body": body.format(**fmt), "created_at": ts})
            ts += timedelta(minutes=rng.randint(2, 6 * 60))
    for i, m in enumerate(msgs, 1):
        m["id"] = i
    return msgs


def build_reports(listings: list[dict], users: list[User], as_of: datetime) -> list[dict]:
    """Prior reports against bad-history sellers (open or reviewed), plus a few dismissed
    reports against normal sellers so that a report alone is not proof."""
    rng = _rng("reports")
    buyers = [u for u in users if u.role == "buyer"]
    moderators = [u for u in users if u.role == "moderator"]
    by_seller = defaultdict(list)
    for l in listings:
        by_seller[l["seller_id"]].append(l)
    bad = [u for u in users if u.bad_history and by_seller.get(u.id)]
    reports = []

    def report(listing, reason, details, status):
        created = listing["created_at"] + timedelta(
            seconds=rng.uniform(600, max(1200, (as_of - listing["created_at"]).total_seconds() - 60)))
        created = min(created, as_of - timedelta(minutes=5))
        mod = rng.choice(moderators) if status != "open" else None
        reports.append({
            "listing_id": listing["id"], "reporter_id": rng.choice(buyers).id, "reason": reason,
            "details": details, "status": status, "created_at": created,
            "resolved_by": mod.id if mod else None,
            "resolved_at": min(created + timedelta(hours=rng.randint(2, 48)), as_of) if mod else None,
        })

    # Odd-indexed bad sellers always have reports (the even ones are the new accounts;
    # some of those get reports too).
    for i, u in enumerate(bad):
        if i % 2 == 1 or rng.random() < 0.3:
            for _ in range(rng.randint(1, 2)):
                reason, details = rng.choice(REPORT_TEMPLATES)
                report(rng.choice(by_seller[u.id]), reason, details,
                       "open" if rng.random() < 0.6 else "reviewed")
    bad_ids = {u.id for u in users if u.bad_history}
    normal = [l for l in listings if l["seller_id"] not in bad_ids]
    for l in rng.sample(normal, min(3, len(normal))):
        report(l, "wrong_details", "Thought the price was wrong, but it matches the market.", "dismissed")
    reports.sort(key=lambda r: (r["created_at"], r["listing_id"]))
    for i, r in enumerate(reports, 1):
        r["id"] = i
    return reports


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


def write_users(cur, users: list[User]) -> None:
    cols = ["id", "name", "phone", "city", "role", "seller_type", "created_at", "account_age_days"]
    cur.executemany(_upsert_sql("users", cols, None),
                    [{c: getattr(u, c) for c in cols} for u in users])
    _sync_sequence(cur, "users")


def write_listings(cur, rows: list[dict]) -> None:
    # Re-seeding refreshes the listing data but keeps status, created_at and embeddings.
    # (data/embed.py re-embeds a row whenever its embedding text changes.)
    update = [c for c in LISTING_COLS if c not in ("id", "status", "created_at", "updated_at")]
    cur.executemany(_upsert_sql("listings", LISTING_COLS, update), rows)


def write_market(cur, rows: list[tuple], batch: int = MARKET_BATCH) -> None:
    cols = ", ".join(MARKET_COLS)
    types = ["text", "text", "text", "text", "smallint", "integer", "integer", "real", "text",
             "text", "text", "text", "text", "text[]", "text", "text", "bigint", "boolean", "boolean"]
    assert len(types) == len(MARKET_COLS)
    cur.execute(f"CREATE TEMP TABLE IF NOT EXISTS market_stage (LIKE market_comparables) ON COMMIT DROP")
    for start in range(0, len(rows), batch):
        cur.execute("TRUNCATE market_stage")
        with cur.copy(f"COPY market_stage ({cols}) FROM STDIN") as cp:
            cp.set_types(types)
            for row in rows[start:start + batch]:
                cp.write_row(row)
        update = ", ".join(f"{c} = EXCLUDED.{c}" for c in MARKET_COLS if c != "id")
        cur.execute(f"INSERT INTO market_comparables ({cols}) SELECT {cols} FROM market_stage "
                    f"ON CONFLICT (id) DO UPDATE SET {update}")
        print(f"  market_comparables: {min(start + batch, len(rows)):,} / {len(rows):,}", flush=True)


def write_simple(cur, table: str, rows: list[dict]) -> None:
    if rows:
        cols = list(rows[0])
        cur.executemany(_upsert_sql(table, cols, None), rows)
    _sync_sequence(cur, table)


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
    d = date.fromisoformat(value) if value else date.today()
    return datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone.utc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed the Mandi AI database.")
    parser.add_argument("--reset", action="store_true", help="drop all tables and re-run migrations first")
    parser.add_argument("--skip-embeddings", action="store_true", help="don't run data/embed.py afterwards")
    parser.add_argument("--limit", type=int, help="load only this many active listings")
    parser.add_argument("--as-of", help="reference date YYYY-MM-DD for created_at (default: today)")
    args = parser.parse_args(argv)

    as_of = parse_as_of(args.as_of)
    active, market = load_frames(args.limit)
    styles = load_seller_styles()
    users, assignment = build_users(active, styles, as_of)
    listings = listing_rows(active, users, assignment, as_of)
    assert not FORBIDDEN_LISTING_COLS & set(listings[0]), "label columns must not reach listings"
    messages = build_messages(listings, users, as_of)
    reports = build_reports(listings, users, as_of)

    with migrate.connect() as conn:
        if args.reset:
            migrate.reset(conn)
            print("dropped all tables")
        migrate.migrate(conn)
        with conn.transaction(), conn.cursor() as cur:
            write_users(cur, users)
            write_listings(cur, listings)
            write_market(cur, market_rows(market))
            write_simple(cur, "messages", messages)
            write_simple(cur, "reports", reports)
        roles = defaultdict(int)
        for u in users:
            roles[u.role] += 1
        print(f"seeded (as of {as_of.date()}): {roles['seller']} sellers "
              f"({sum(u.seller_type == 'dealer' for u in users)} dealers, "
              f"{sum(u.bad_history for u in users)} with bad history), {roles['buyer']} buyers, "
              f"{roles['moderator']} moderators; {len(listings):,} listings; "
              f"{len(market):,} market comparables; {len(messages)} messages in "
              f"{len({m['listing_id'] for m in messages})} threads; {len(reports)} reports")

    if args.skip_embeddings:
        print("skipping embeddings (run python data/embed.py)")
        return 0
    import embed  # data/embed.py, same directory
    return embed.main([])


if __name__ == "__main__":
    sys.exit(main())
