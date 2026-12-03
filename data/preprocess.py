"""Mandi AI - reproducible preprocessing pipeline for the PakWheels used-car dataset.

Reads   data/raw/pakwheels.csv
Writes  data/processed/eval_holdout.parquet     (500 rows, pricing-agent test set)
        data/processed/active_listings.parquet  (~3,000 snapshot listings the buyer agent searches)
        data/processed/market_data.parquet      (clean rows except the holdout, junk and relistings)
        data/processed/parse_issues.csv         (names that did not parse cleanly)
        data/processed/data_report.md           (row counts, drop reasons, decisions)

Run:    python data/preprocess.py

Deterministic and idempotent: no wall-clock time, a fixed seed, and hash-based
sampling order, so re-running on the same raw file gives identical outputs.

Privacy: the "Owner nam" column is never loaded. "url" and "Ad Reference" are used
internally (city, make/model slug, dedup) and are never written to any output.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("preprocess")

# --------------------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from db.config import PRICE_DATE_YEAR, PRICE_BASIS  # noqa: E402
RAW_PATH = ROOT / "raw" / "pakwheels.csv"
OUT_DIR = ROOT / "processed"

SEED = 42
REFERENCE_YEAR = 2026  # car_age = REFERENCE_YEAR - year (fixed, not "today", for idempotency)

YEAR_MIN, YEAR_MAX = 1950, 2026
MILEAGE_MIN, MILEAGE_MAX = 0, 1_000_000
ENGINE_CC_MIN, ENGINE_CC_MAX = 600, 8_000
SUSPECT_MILEAGE_KM, SUSPECT_MIN_AGE = 1_000, 2

OUTLIER_MIN_GROUP = 5          # make+model+year rows needed to judge a price (fallback group)
OUTLIER_MIN_VARIANT_GROUP = 8  # make+model+variant+year rows needed to use the variant group

# Audit fix 4: junk rows dropped from market data (never from active listings).
JUNK_PRICE_MIN_GROUP = 5                 # make+model+year rows needed to judge a price
JUNK_PRICE_RATIO_LOW, JUNK_PRICE_RATIO_HIGH = 0.2, 5.0   # vs the group median: ~10x typos
JUNK_KM_PER_YEAR = 100_000               # more than this per year of age is impossible use
SEQUENTIAL_MILEAGES = {12_345, 123_456, 1_234_567}
HOLDOUT_N = 500
ACTIVE_N = 3_000
MIN_COMPARABLES = 5          # market rows with same make+model and year +-1
CITY_STRAT_MIN = 70          # cities with fewer clean rows are "other" for stratification
POPULAR_MIN_ACTIVE = 40      # floor per popular model in active_listings

# Upper edges in lakh; last band is open-ended.
PRICE_BAND_EDGES = [10, 20, 35, 60, 100, 200]
PRICE_BAND_LABELS = ["<10L", "10-20L", "20-35L", "35-60L", "60-100L", "100-200L", "200L+"]

POPULAR_MODELS = [
    ("Toyota", "Corolla"), ("Honda", "Civic"), ("Honda", "City"), ("Suzuki", "Alto"),
    ("Suzuki", "Cultus"), ("Suzuki", "Mehran"), ("Suzuki", "Wagon R"), ("Suzuki", "Swift"),
    ("Suzuki", "Bolan"), ("Toyota", "Vitz"), ("Toyota", "Yaris Sedan"), ("Toyota", "Passo"),
    ("Daihatsu", "Mira"), ("Daihatsu", "Cuore"), ("Honda", "Vezel"), ("Toyota", "Prado"),
    ("Toyota", "Land Cruiser"), ("Toyota", "Hilux"), ("Toyota", "Fortuner"), ("Toyota", "Aqua"),
    ("Toyota", "Prius"), ("Kia", "Sportage"), ("Hyundai", "Tucson"), ("Nissan", "Dayz"),
]

# Raw columns that define "the same ad content". Two rows equal on all of these are reposts.
# Also hashed into listing_id (unique by construction once reposts are removed).
CONTENT_COLS = ["nam", "Price", "Year", "Millage", "Fuel", "Transmission", "Province",
                "Color", "Assembly", "Engine Capacity", "Body Type", "Features"]

# Curated make list: URL-slug prefix -> (canonical make, keep prefix words in the model name).
MAKES: dict[str, tuple[str, bool]] = {
    "adam": ("Adam", False), "audi": ("Audi", False), "baic": ("BAIC", False),
    "baw": ("BAW", False), "bentley": ("Bentley", False), "bmw": ("BMW", False),
    "byd": ("BYD", False), "cadillac": ("Cadillac", False), "changan": ("Changan", False),
    "chery": ("Chery", False), "chevrolet": ("Chevrolet", False), "daehan": ("Daehan", False),
    "daewoo": ("Daewoo", False), "daihatsu": ("Daihatsu", False), "datsun": ("Datsun", False),
    "deepal": ("Deepal", False), "dfsk": ("DFSK", False), "dodge": ("Dodge", False),
    "dongfeng": ("Dongfeng", False), "faw": ("FAW", False), "fiat": ("Fiat", False),
    "ford": ("Ford", False), "genesis": ("Genesis", False), "gmc": ("GMC", False),
    "gugo": ("GUGO", False), "haval": ("Haval", False), "honda": ("Honda", False),
    "honri": ("Honri", False), "hummer": ("Hummer", False), "hyundai": ("Hyundai", False),
    "infiniti": ("Infiniti", False), "isuzu": ("Isuzu", False), "jac": ("JAC", False),
    "jaguar": ("Jaguar", False), "jeep": ("Jeep", False), "jetour": ("Jetour", False),
    "jmc": ("JMC", False), "jw-forland": ("JW Forland", False), "kaiser": ("Kaiser", False),
    "kia": ("Kia", False), "lamborghini": ("Lamborghini", False),
    "land-rover": ("Land Rover", False), "range-rover": ("Land Rover", True),
    "lexus": ("Lexus", False), "master": ("Master", False), "mazda": ("Mazda", False),
    "mercedes-benz": ("Mercedes-Benz", False), "mercedes": ("Mercedes-Benz", False),
    "mg": ("MG", False), "mini": ("MINI", False), "mitsubishi": ("Mitsubishi", False),
    "mushtaq": ("Mushtaq", False), "nissan": ("Nissan", False), "opel": ("Opel", False),
    "ora": ("ORA", False), "peugeot": ("Peugeot", False), "porsche": ("Porsche", False),
    "power": ("Power", False), "prince": ("Prince", False), "proton": ("Proton", False),
    "rinco": ("Rinco", False), "roma": ("Roma", False), "seres": ("Seres", False),
    "sogo": ("Sogo", False), "sokon": ("Sokon", False), "ssangyong": ("SsangYong", False),
    "subaru": ("Subaru", False), "suzuki": ("Suzuki", False), "tank": ("Tank", False),
    "tesla": ("Tesla", False), "toyota": ("Toyota", False), "united": ("United", False),
    "volkswagen": ("Volkswagen", False), "volvo": ("Volvo", False),
}

# Place names (city from URL slug, and registered_in). Keys/values are slugs.
# Only true spelling variants / same-place duplicates are merged; neighbourhoods are not.
PLACE_ALIASES = {
    "dgkhan": "dera-ghazi-khan",
    "d-g-khan": "dera-ghazi-khan",
    "feroz-watan": "feroz-watwan",
    "kazi-ahmed": "qazi-ahmed",
    "nowshera-cantt": "nowshera",
    "sara-e-alamgir": "sarai-alamgir",
    "swatmingora": "swat",
    "mingora": "swat",
    "mirpur-a-k": "mirpur-ak",
    "hub-balochistan": "hub",
    "other": "unspecified",
}
# Display names where plain title case of the slug would be wrong or ugly.
PLACE_DISPLAY = {
    "mirpur-ak": "Mirpur (AJK)", "kotli-ak": "Kotli (AJK)", "dadyal-ak": "Dadyal (AJK)",
    "mian-wali": "Mianwali", "muzaffar-gargh": "Muzaffargarh", "pak-pattan-sharif": "Pakpattan",
    "depal-pur": "Depalpur", "dunia-pur": "Dunyapur", "shuja-abad": "Shujabad",
    "ahmed-pur-east": "Ahmedpur East", "kn-shah": "K.N. Shah", "sumandari": "Samundri",
    "fort-abbass": "Fort Abbas", "kallar-saddiyian": "Kallar Syedan",
    "tandiliyawala": "Tandlianwala", "takhtbai": "Takht Bhai", "chak-jhumra": "Chak Jhumra",
}
PROVINCES = {"punjab": "Punjab", "sindh": "Sindh", "balochistan": "Balochistan",
             "khyber-pakhtunkhwa": "Khyber Pakhtunkhwa", "kpk": "Khyber Pakhtunkhwa"}

# Colour tokens -> base colour. The LAST matching token wins ("Bluish Black" -> black).
COLOR_TOKENS = {
    "white": "white", "ivory": "white",
    "black": "black", "ebony": "black", "onyx": "black",
    "silver": "silver",
    "grey": "grey", "gray": "grey", "graphite": "grey", "gun": "grey", "gunmetal": "grey",
    "charcoal": "grey", "titanium": "grey", "steel": "grey", "metal": "grey", "slate": "grey",
    "red": "red", "maroon": "red", "mehroon": "red", "burgundy": "red", "burgendy": "red",
    "wine": "red", "redwine": "red", "crimson": "red", "cherry": "red", "ruby": "red",
    "blue": "blue", "bluish": "blue", "skyblue": "blue", "navy": "blue", "indigo": "blue",
    "turquoise": "blue", "turwouise": "blue", "cyan": "blue", "aqua": "blue", "teal": "blue",
    "green": "green", "olive": "green", "emerald": "green", "mint": "green", "verde": "green",
    "brown": "brown", "bronze": "brown", "chocolate": "brown", "coffee": "brown",
    "copper": "brown", "mocha": "brown",
    "beige": "beige", "sand": "beige", "champagne": "beige", "cream": "beige", "khaki": "beige",
    "flaxen": "beige",
    "gold": "gold", "golden": "gold",
}
# Used only if no strong token matched ("Snow Pearl" -> white).
COLOR_WEAK_TOKENS = {"pearl": "white", "snow": "white", "frost": "white", "platinum": "silver"}
COLOR_BASES = ["white", "black", "silver", "grey", "red", "blue", "green", "brown", "beige",
               "gold", "other"]

URL_RE = re.compile(r"/used-cars/(?P<slug>.+)-(?P<year>\d{4})-for-sale-in-(?P<city>.+)-\d+/?$")
PRICE_RE = re.compile(r"^PKR\s*([\d.,]+)\s*(lacs?|lakhs?|crores?)?$", re.IGNORECASE)
MILEAGE_RE = re.compile(r"^([\d,]+)\s*km$", re.IGNORECASE)
ENGINE_RE = re.compile(r"^([\d.,]+)\s*(cc|kwh)$", re.IGNORECASE)


# --------------------------------------------------------------------------- parsers
def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def parse_price(raw: object) -> int | None:
    """'PKR 23.9 lacs' -> 2_390_000; 'PKR 3.15 crore' -> 31_500_000; 'Call for price' -> None."""
    if not isinstance(raw, str):
        return None
    m = PRICE_RE.match(raw.strip())
    if not m:
        return None
    number = Decimal(m.group(1).replace(",", ""))
    unit = (m.group(2) or "").lower()
    if unit.startswith("crore"):
        number *= 10_000_000
    elif unit.startswith(("lac", "lakh")):
        number *= 100_000
    value = int(number.to_integral_value())
    return value if value > 0 else None


def parse_mileage(raw: object) -> int | None:
    if not isinstance(raw, str):
        return None
    m = MILEAGE_RE.match(raw.strip())
    return int(m.group(1).replace(",", "")) if m else None


def parse_engine(raw: object) -> tuple[int | None, float | None]:
    """'1300 cc' -> (1300, None); '71.0 kWh' -> (None, 71.0)."""
    if not isinstance(raw, str):
        return None, None
    m = ENGINE_RE.match(raw.strip())
    if not m:
        return None, None
    number = float(m.group(1).replace(",", ""))
    if m.group(2).lower() == "kwh":
        return None, number
    return int(round(number)), None


def place_slug(raw: object) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = slugify(raw)
    return PLACE_ALIASES.get(s, s)


def place_display(slug: str) -> str:
    if slug in PLACE_DISPLAY:
        return PLACE_DISPLAY[slug]
    return " ".join(w.capitalize() for w in slug.split("-"))


def canonical_city(raw_slug: str) -> str:
    return place_display(place_slug(raw_slug))


def canonical_registration(raw: object) -> str | None:
    s = place_slug(raw)
    if s is None:
        return None
    if s in ("un-registered", "unregistered"):
        return "unregistered"
    if s in PROVINCES:
        return PROVINCES[s]
    return place_display(s)


def color_base(raw: object) -> str:
    if not isinstance(raw, str):
        return "other"
    tokens = re.findall(r"[a-z]+", raw.lower())
    strong = [COLOR_TOKENS[t] for t in tokens if t in COLOR_TOKENS]
    if strong:
        return strong[-1]
    weak = [COLOR_WEAK_TOKENS[t] for t in tokens if t in COLOR_WEAK_TOKENS]
    return weak[-1] if weak else "other"


def parse_features(raw: object) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    return sorted({str(v).strip() for v in value if str(v).strip()})


def match_make(slug: str) -> str | None:
    """Longest curated make prefix of a make-model slug."""
    best = None
    for prefix in MAKES:
        if (slug == prefix or slug.startswith(prefix + "-")) and (best is None or len(prefix) > len(best)):
            best = prefix
    return best


def parse_name(base_name: str, slug: str) -> dict:
    """Split a year-less car name into make / model / variant using the URL make-model slug.

    The slug ('suzuki-wagon-r') equals the slugified first k words of the name
    ('Suzuki Wagon R VXL'), which tells us where the model ends. The make prefix of the
    slug comes from the curated MAKES list.
    """
    out = {"make": None, "model": None, "variant": None, "model_slug": None, "issue": None}
    prefix = match_make(slug)
    if prefix is None:
        out["issue"] = "make not in curated list"
        return out
    make, keep_prefix = MAKES[prefix]
    out["make"] = make
    out["model_slug"] = slug[len(prefix):].strip("-") if not keep_prefix else slug
    tokens = base_name.split(" ")

    k_model = next((k for k in range(1, len(tokens) + 1) if slugify(" ".join(tokens[:k])) == slug), None)
    j_make = 0 if keep_prefix else next(
        (j for j in range(1, len(tokens) + 1) if slugify(" ".join(tokens[:j])) == prefix), None)

    if k_model is None or j_make is None or j_make >= k_model:
        # Name disagrees with slug: trust the slug for make/model, keep the full name as variant.
        out["model"] = " ".join(w.capitalize() for w in out["model_slug"].split("-")) or None
        out["variant"] = base_name or None
        out["issue"] = "name does not start with URL make-model slug"
        return out

    out["model"] = " ".join(tokens[j_make:k_model])
    out["variant"] = " ".join(tokens[k_model:]) or None
    if out["model_slug"] == "other":
        out["issue"] = "generic model 'Other'"
    return out


def _as_text(value: object) -> str:
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def stable_hash(*parts: object, length: int = 12) -> str:
    payload = "\x1f".join(_as_text(p) for p in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def row_hashes(df: pd.DataFrame, cols: list[str], length: int = 12) -> list[str]:
    """stable_hash over each row of `cols` (vectorised via zip; row-wise apply is very slow)."""
    return [stable_hash(*vals, length=length) for vals in zip(*(df[c].tolist() for c in cols))]


def order_key(ids: pd.Series, purpose: str) -> pd.Series:
    """Deterministic pseudo-random order that depends only on (SEED, purpose, id)."""
    return ids.map(lambda i: hashlib.sha256(f"{SEED}:{purpose}:{i}".encode()).hexdigest())


def price_band(price_lakh: pd.Series) -> pd.Series:
    bins = [-np.inf] + PRICE_BAND_EDGES + [np.inf]
    return pd.cut(price_lakh, bins=bins, labels=PRICE_BAND_LABELS, right=False).astype(str)


# --------------------------------------------------------------------------- ledger
@dataclass
class Ledger:
    steps: list[dict] = field(default_factory=list)
    drops: dict[str, pd.DataFrame] = field(default_factory=dict)
    notes: dict[str, object] = field(default_factory=dict)

    def record(self, step: str, before: int, after: int, reason: str,
               dropped: pd.DataFrame | None = None) -> None:
        self.steps.append({"step": step, "before": before, "after": after,
                           "dropped": before - after, "reason": reason})
        if dropped is not None and len(dropped):
            self.drops[step] = dropped
        log.info("%-34s %6d -> %6d  (-%d) %s", step, before, after, before - after, reason)


# --------------------------------------------------------------------------- pipeline
def load_raw(path: Path, ledger: Ledger) -> pd.DataFrame:
    # "Owner nam" is personal data: never loaded, so it cannot leak into any output.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""],
                     usecols=lambda c: c != "Owner nam", encoding="utf-8")
    assert "Owner nam" not in df.columns
    df["_row"] = np.arange(len(df))  # file order, used for "keep last" dedup
    ledger.record("load", len(df), len(df), f"read {path.name}; 'Owner nam' not loaded")
    ledger.notes["raw_rows"] = len(df)

    m = df["url"].str.extract(URL_RE)
    bad = m["slug"].isna()
    before = len(df)
    dropped = df.loc[bad, ["nam"]]
    df, m = df[~bad], m[~bad]
    ledger.record("drop_unparseable_url", before, len(df),
                  "listing URL did not match the expected pattern", dropped)
    df["_slug"] = m["slug"]
    df["_city_slug"] = m["city"]
    df["_slug_year_mismatch"] = m["year"] != df["Year"]
    return df


def deduplicate(df: pd.DataFrame, ledger: Ledger) -> pd.DataFrame:
    before = len(df)
    dup_ad = df["Ad Reference"].duplicated(keep="last")
    ledger.notes["dup_ad_groups"] = int(df.loc[dup_ad, "Ad Reference"].nunique())
    dropped = df.loc[dup_ad, ["nam", "Price"]]
    df = df[~dup_ad]
    ledger.record("dedup_ad_id", before, len(df),
                  "same ad ID scraped twice; kept last occurrence in file order", dropped)

    before = len(df)
    # Content hash over CONTENT_COLS; also becomes listing_id, unique once reposts are gone.
    df = df.assign(_content=row_hashes(df, CONTENT_COLS))
    repost = df["_content"].duplicated(keep="first")
    group_sizes = df["_content"].value_counts()
    ledger.notes["repost_groups"] = int((group_sizes > 1).sum())
    ledger.notes["repost_groups_city_differs"] = int(
        df.groupby("_content")["_city_slug"].nunique().gt(1).sum())
    dropped = df.loc[repost, ["nam", "Price"]]
    df = df[~repost]
    ledger.record("dedup_reposts", before, len(df),
                  "identical except ad ID / URL; kept first per group", dropped)
    return df


def clean(df: pd.DataFrame, ledger: Ledger) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["listing_id"] = "ML-" + df["_content"]

    # ---- price
    df["price_pkr"] = df["Price"].map(parse_price).astype("Int64")
    before = len(df)
    bad = df["price_pkr"].isna()
    ledger.notes["price_bad_values"] = df.loc[bad, "Price"].value_counts().to_dict()
    dropped = df.loc[bad, ["nam", "Price"]]
    df = df[~bad]
    ledger.record("drop_no_price", before, len(df), "no usable price ('Call for price')", dropped)

    # ---- year
    df["year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    before = len(df)
    bad = df["year"].isna() | (df["year"] < YEAR_MIN) | (df["year"] > YEAR_MAX)
    dropped = df.loc[bad, ["nam", "Year"]]
    df = df[~bad]
    ledger.record("drop_year_range", before, len(df), f"model year outside {YEAR_MIN}-{YEAR_MAX}", dropped)

    # ---- name -> make / model / variant
    df["name"] = (df["nam"].str.replace(r"\s+(19|20)\d{2}$", "", regex=True)
                  .str.replace(r"\s+", " ", regex=True).str.strip())
    parsed = pd.DataFrame([parse_name(n, s) for n, s in zip(df["name"], df["_slug"])], index=df.index)
    df[["make", "model", "variant", "_model_slug"]] = parsed[["make", "model", "variant", "model_slug"]]
    issues = parsed["issue"].notna() | df["_slug_year_mismatch"]
    parse_issues = pd.DataFrame({
        "name": df.loc[issues, "nam"],
        "make_model_slug": df.loc[issues, "_slug"],  # make-model part only, no ad ID
        "issue": parsed.loc[issues, "issue"].fillna("URL year differs from Year"),
        "kept": parsed.loc[issues, "make"].notna(),
    })
    # One display spelling per (make, model slug): the most common one.
    canon = (df.dropna(subset=["make"]).groupby(["make", "_model_slug"])["model"]
             .agg(lambda s: sorted(s.value_counts().items(), key=lambda kv: (-kv[1], kv[0]))[0][0]))
    df["model"] = [canon.get((mk, ms), mo) if mk is not None else None
                   for mk, ms, mo in zip(df["make"], df["_model_slug"], df["model"])]
    ledger.notes["raw_make_tokens"] = (df.assign(t=df["name"].str.split(" ").str[0])
                                       .groupby("t")["make"].first().to_dict())
    before = len(df)
    bad = df["make"].isna() | df["model"].isna()
    dropped = df.loc[bad, ["nam"]]
    df = df[~bad]
    ledger.record("drop_unparsed_name", before, len(df), "make/model could not be parsed", dropped)
    # Display name rebuilt from canonical parts so it always agrees with make/model
    # ("KIA Sportage FWD" -> "Kia Sportage FWD", "Range Rover Sport" -> "Land Rover Range Rover Sport").
    df["name"] = (df["make"] + " " + df["model"] + (" " + df["variant"]).fillna("")).str.strip()

    # ---- engine / battery
    eng = df["Engine Capacity"].map(parse_engine)
    df["engine_cc"] = pd.array([e[0] for e in eng], dtype="Int64")
    df["battery_kwh"] = pd.array([e[1] for e in eng], dtype="Float64")
    df["fuel"] = df["Fuel"].str.strip().str.lower()
    is_ev = df["battery_kwh"].notna()
    ledger.notes["ev_rows"] = int(is_ev.sum())
    ledger.notes["ev_fuel_mismatch"] = int((is_ev != (df["fuel"] == "electric")).sum())
    before = len(df)
    bad = ~is_ev & (df["engine_cc"].isna() | (df["engine_cc"] < ENGINE_CC_MIN) | (df["engine_cc"] > ENGINE_CC_MAX))
    bad |= is_ev & (df["battery_kwh"] <= 0)
    dropped = df.loc[bad, ["nam", "Engine Capacity"]]
    df = df[~bad]
    ledger.record("drop_engine_range", before, len(df),
                  f"non-electric engine outside {ENGINE_CC_MIN}-{ENGINE_CC_MAX} cc", dropped)

    # ---- mileage
    df["mileage_km"] = df["Millage"].map(parse_mileage).astype("Int64")
    before = len(df)
    bad = df["mileage_km"].isna() | (df["mileage_km"] < MILEAGE_MIN) | (df["mileage_km"] > MILEAGE_MAX)
    dropped = df.loc[bad, ["nam", "Millage"]]
    df = df[~bad]
    ledger.record("drop_mileage_range", before, len(df),
                  f"mileage outside {MILEAGE_MIN:,}-{MILEAGE_MAX:,} km", dropped)

    # ---- simple categorical columns
    df["transmission"] = df["Transmission"].str.strip().str.lower()
    before = len(df)
    bad = ~df["transmission"].isin(["automatic", "manual"])
    dropped = df.loc[bad, ["nam", "Transmission"]]
    df = df[~bad]
    ledger.record("drop_bad_transmission", before, len(df), "transmission not automatic/manual", dropped)

    df["assembly"] = df["Assembly"].str.strip().str.lower()
    df["body_type"] = df["Body Type"].str.strip().replace({"N/A": None, "": None})
    df["color_raw"] = df["Color"].str.strip()
    df["color_base"] = df["color_raw"].map(color_base)
    df["features"] = df["Features"].map(parse_features)

    # ---- places
    df["city"] = df["_city_slug"].map(canonical_city)
    df["registered_in"] = df["Province"].map(canonical_registration)
    ledger.notes["city_merges"] = place_merge_table(df["_city_slug"], df["city"])
    ledger.notes["registration_map"] = (df.groupby(["Province", "registered_in"]).size()
                                        .reset_index(name="rows"))

    # ---- derived
    df["year"] = df["year"].astype("int64")
    df["price_pkr"] = df["price_pkr"].astype("int64")
    df["mileage_km"] = df["mileage_km"].astype("int64")
    df["car_age"] = REFERENCE_YEAR - df["year"]
    df["price_lakh"] = (df["price_pkr"] / 100_000).round(2)
    df["price_band"] = price_band(df["price_lakh"])
    df["is_mileage_suspect"] = (df["car_age"] >= SUSPECT_MIN_AGE) & (df["mileage_km"] < SUSPECT_MILEAGE_KM)

    # Looser "same physical car" key, used so relistings (e.g. same car at a new price)
    # cannot be split across holdout and market data.
    df["dedup_group_id"] = ["DG-" + h for h in row_hashes(
        df, ["name", "year", "mileage_km", "city", "color_raw", "engine_cc", "battery_kwh",
             "transmission"], length=10)]

    df = flag_selection_outliers(df, ledger)
    return df, parse_issues


def place_merge_table(raw_slugs: pd.Series, canonical: pd.Series) -> pd.DataFrame:
    t = pd.DataFrame({"raw": raw_slugs, "canonical": canonical}).value_counts().reset_index(name="rows")
    t["default_display"] = t["raw"].map(lambda s: " ".join(w.capitalize() for w in s.split("-")))
    t["kind"] = np.where(t["raw"].map(lambda s: PLACE_ALIASES.get(s, s)) != t["raw"], "alias merge",
                         np.where(t["canonical"] != t["default_display"], "display fix", ""))
    return t[t["kind"] != ""].drop(columns="default_display").sort_values(["canonical", "raw"])


def flag_selection_outliers(df: pd.DataFrame, ledger: Ledger) -> pd.DataFrame:
    """The original (D11) outlier rule, per make+model+year over all clean rows.

    Used only to select the holdout and active listings, so the 3,004 active listings (and
    their descriptions and embeddings) stay exactly as first drawn. The published label
    `is_price_outlier` is recomputed afterwards by flag_price_outliers (audit fix 3)."""
    keys = ["make", "model", "year"]
    stats = df.groupby(keys)["price_pkr"].agg(
        _n="size", _q1=lambda s: s.quantile(0.25), _q3=lambda s: s.quantile(0.75))
    joined = df[keys].join(stats, on=keys)
    size, q1, q3 = joined["_n"], joined["_q1"], joined["_q3"]
    iqr = q3 - q1
    eligible = size >= OUTLIER_MIN_GROUP
    df["_selection_outlier"] = eligible & ((df["price_pkr"] < q1 - 1.5 * iqr) | (df["price_pkr"] > q3 + 1.5 * iqr))
    ledger.notes["selection_outliers"] = int(df["_selection_outlier"].sum())
    return df


def junk_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Audit fix 4: one boolean column per junk rule (data-entry errors, not unusual cars)."""
    keys = ["make", "model", "year"]
    grouped = df.groupby(keys)["price_pkr"]
    ratio = df["price_pkr"] / grouped.transform("median")
    km = df["mileage_km"]
    age = (REFERENCE_YEAR - df["year"]).clip(lower=1)
    return pd.DataFrame({
        "price_vs_median": (grouped.transform("size") >= JUNK_PRICE_MIN_GROUP)
                           & ((ratio < JUNK_PRICE_RATIO_LOW) | (ratio > JUNK_PRICE_RATIO_HIGH)),
        "mileage_repeated_digit": km.astype(str).map(lambda s: len(s) >= 5 and len(set(s)) == 1),
        "mileage_sequential": km.isin(SEQUENTIAL_MILEAGES),
        "mileage_per_year": km / age > JUNK_KM_PER_YEAR,
    }, index=df.index)


def _price_fences(df: pd.DataFrame, base: pd.DataFrame, keys: list[str], min_n: int) -> pd.DataFrame:
    """Q1/Q3 of `base` per group (groups with >= min_n rows), aligned to df's rows."""
    stats = base.dropna(subset=keys).groupby(keys)["price_pkr"].agg(
        _n="size", _q1=lambda s: s.quantile(0.25), _q3=lambda s: s.quantile(0.75))
    stats = stats[stats["_n"] >= min_n]
    return df[keys].join(stats, on=keys)


def flag_price_outliers(df: pd.DataFrame, use_for_stats: pd.Series, ledger: Ledger) -> pd.Series:
    """Audit fix 3: Tukey fences per make+model+variant+year when that group has at least
    OUTLIER_MIN_VARIANT_GROUP rows, else per make+model+year (>= OUTLIER_MIN_GROUP rows),
    else not judged. Rows without a variant always use the fallback. Quartiles come from
    the rows in `use_for_stats` (clean rows minus junk)."""
    base = df[use_for_stats]
    var = _price_fences(df, base, ["make", "model", "variant", "year"], OUTLIER_MIN_VARIANT_GROUP)
    yr = _price_fences(df, base, ["make", "model", "year"], OUTLIER_MIN_GROUP)
    use_variant = var["_n"].notna()
    q1 = var["_q1"].where(use_variant, yr["_q1"])
    q3 = var["_q3"].where(use_variant, yr["_q3"])
    iqr = q3 - q1
    low = (df["price_pkr"] < q1 - 1.5 * iqr).fillna(False)
    high = (df["price_pkr"] > q3 + 1.5 * iqr).fillna(False)
    flag = (low | high).astype(bool)
    n = ledger.notes
    n["outlier_rows_variant"] = int(use_variant.sum())
    n["outlier_rows_fallback"] = int((~use_variant & yr["_n"].notna()).sum())
    n["outlier_rows_unjudged"] = int(q1.isna().sum())
    n["outlier_groups_variant"] = int(var.loc[use_variant].drop_duplicates().shape[0])
    n["outlier_low"], n["outlier_high"] = int(low.sum()), int(high.sum())
    return flag


# --------------------------------------------------------------------------- sampling
def stratified_order(df: pd.DataFrame, strata: list[str], purpose: str) -> pd.DataFrame:
    """Sort by strata (nested) and then by a seeded hash, ready for systematic sampling.

    Systematic sampling over this order is implicit proportional stratification: every
    stratum (and every nested sub-stratum) gets its share of rows to within +-1,
    which plain per-stratum rounding cannot do when there are thousands of tiny strata.
    """
    out = df.copy()
    out["_band_idx"] = out["price_band"].map(PRICE_BAND_LABELS.index)
    out["_order"] = order_key(out["listing_id"], purpose)
    sort_cols = [("_band_idx" if c == "price_band" else c) for c in strata] + ["_order"]
    return out.sort_values(sort_cols, kind="mergesort")


def systematic_positions(pool_size: int, n: int) -> list[int]:
    step = pool_size / n
    return [int(step * (i + 0.5)) for i in range(min(n, pool_size))]


def window_keys(make: str, model: str, year: int) -> list[tuple]:
    return [(make, model, y) for y in (year - 1, year, year + 1)]


def select_holdout(df: pd.DataFrame, ledger: Ledger) -> pd.Index:
    counts = Counter(zip(df["make"], df["model"], df["year"]))

    def window(make, model, year):
        return sum(counts[k] for k in window_keys(make, model, year))

    group_size = df.groupby("dedup_group_id")["listing_id"].transform("size")
    pre_window = pd.Series([window(a, b, c) for a, b, c in zip(df["make"], df["model"], df["year"])],
                           index=df.index)
    elig = df[~df["_selection_outlier"] & (group_size == 1) & (pre_window - 1 >= MIN_COMPARABLES)].copy()
    ledger.notes["holdout_eligible"] = len(elig)
    ledger.notes["holdout_excluded_outlier"] = int(df["_selection_outlier"].sum())
    ledger.notes["holdout_excluded_group"] = int((group_size > 1).sum())
    ledger.notes["holdout_excluded_comparables"] = int((pre_window - 1 < MIN_COMPARABLES).sum())

    rows = list(stratified_order(elig, ["make", "price_band"], "holdout").itertuples())

    held_keys: Counter = Counter()
    chosen: list = []
    taken: set[int] = set()

    def try_take(pos: int) -> bool:
        row = rows[pos]
        key = (row.make, row.model, row.year)
        counts[key] -= 1  # removing this row from market data
        affected = [k for k in window_keys(*key) if held_keys[k] > 0 or k == key]
        if all(window(*k) >= MIN_COMPARABLES for k in affected):
            held_keys[key] += 1
            chosen.append(row.Index)
            taken.add(pos)
            return True
        counts[key] += 1
        return False

    # Systematic pick; if a row would leave too few comparables, take the next row in order
    # (almost always in the same make / price band).
    cursor, skipped = 0, 0
    for target in systematic_positions(len(rows), HOLDOUT_N):
        cursor = max(cursor, target)
        while cursor < len(rows) and not try_take(cursor):
            cursor += 1
            skipped += 1
        cursor += 1
    for pos in range(len(rows)):  # wrap around only if we ran off the end
        if len(chosen) >= HOLDOUT_N:
            break
        if pos not in taken:
            try_take(pos)
    ledger.notes["holdout_skipped_for_comparables"] = skipped
    return pd.Index(chosen)


def select_active(pool: pd.DataFrame, ledger: Ledger) -> pd.Index:
    pool = pool.copy()
    pool["_dedup_order"] = order_key(pool["listing_id"], "active-dedup")
    # At most one listing per physical car in the marketplace.
    pool = pool.sort_values("_dedup_order").drop_duplicates("dedup_group_id", keep="first")
    ordered = stratified_order(pool, ["make", "city_group", "price_band"], "active")
    by_hash = ordered.sort_values("_order")
    popular_masks = {f"{mk} {mo}": (by_hash["make"] == mk) & (by_hash["model"] == mo)
                     for mk, mo in POPULAR_MODELS}

    def draw(n_systematic: int) -> tuple[pd.Index, dict]:
        chosen = ordered.index[systematic_positions(len(ordered), n_systematic)]
        topups = {}
        for label, is_model in popular_masks.items():
            have = int(is_model.loc[chosen].sum())
            if have < POPULAR_MIN_ACTIVE:
                extra = by_hash[is_model & ~by_hash.index.isin(chosen)].index[: POPULAR_MIN_ACTIVE - have]
                chosen = chosen.append(extra)
                topups[label] = len(extra)
        return chosen, topups

    # Shrink the systematic sample to make room for popular-model top-ups: binary-search the
    # smallest systematic size whose total (systematic + top-ups) reaches ACTIVE_N.
    lo, hi = max(1, ACTIVE_N - len(POPULAR_MODELS) * POPULAR_MIN_ACTIVE), ACTIVE_N
    while lo < hi:
        mid = (lo + hi) // 2
        if len(draw(mid)[0]) >= ACTIVE_N:
            hi = mid
        else:
            lo = mid + 1
    n_sys = lo
    chosen, topups = draw(n_sys)
    ledger.notes["active_systematic_n"] = n_sys
    ledger.notes["active_popular_topups"] = topups
    return chosen


# --------------------------------------------------------------------------- audit fixes
def comparable_window(market: pd.DataFrame) -> Counter:
    return Counter(zip(market["make"], market["model"], market["year"]))


def apply_market_fixes(clean_df: pd.DataFrame, holdout_idx: pd.Index, active_idx: pd.Index,
                       ledger: Ledger) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit fixes 3-5, applied after the split so active listings are never changed.

    - fix 3: `is_price_outlier` recomputed per variant group (flag_price_outliers).
    - fix 4: junk rows (junk_rules) are dropped from market data and the holdout. Active
      listings that match a rule are kept everywhere and only reported.
    - fix 5: market data keeps one row per dedup_group_id (the active listing if the group
      has one, else the first row in a seeded hash order, which is neutral on price).
    - the holdout loses junk rows (dropped) and rows that are now outliers or have fewer
      than MIN_COMPARABLES comparables left (moved to market data). It is not refilled.

    Returns (market, holdout). Sets clean_df["is_price_outlier"].
    """
    n = ledger.notes
    is_active = pd.Series(clean_df.index.isin(active_idx), index=clean_df.index)
    is_hold = pd.Series(clean_df.index.isin(holdout_idx), index=clean_df.index)
    junk = junk_rules(clean_df)
    is_junk = junk.any(axis=1)

    # fix 3
    before = clean_df["_selection_outlier"]
    clean_df["is_price_outlier"] = flag_price_outliers(clean_df, ~is_junk, ledger)
    n["outliers_before"] = int(before.sum())
    n["outliers_before_active"] = int((before & is_active).sum())
    n["outlier_label_flips_active"] = int((before != clean_df["is_price_outlier"])[is_active].sum())

    # fix 4
    n["junk_rules"] = pd.DataFrame([
        {"rule": rule, "rows": int(m.sum()), "market (dropped)": int((m & ~is_active & ~is_hold).sum()),
         "active (kept)": int((m & is_active).sum()), "holdout (dropped)": int((m & is_hold).sum())}
        for rule, m in junk.items()] + [
        {"rule": "any rule", "rows": int(is_junk.sum()),
         "market (dropped)": int((is_junk & ~is_active & ~is_hold).sum()),
         "active (kept)": int((is_junk & is_active).sum()), "holdout (dropped)": int((is_junk & is_hold).sum())}])
    hits = clean_df.loc[is_junk & is_active, ["listing_id", "name", "year", "price_pkr", "mileage_km"]].copy()
    hits["rules"] = [", ".join(r for r in junk.columns if junk.at[i, r]) for i in hits.index]
    n["junk_active"] = hits.sort_values("listing_id")

    market = clean_df[~is_hold]
    n["market_before_fixes"] = len(market)
    drop = is_junk[market.index] & ~is_active[market.index]
    ledger.record("market_drop_junk", len(market), int((~drop).sum()),
                  "fix 4: junk price or mileage (active listings kept)",
                  market.loc[drop, ["name", "price_pkr", "mileage_km"]])
    market = market[~drop]

    # fix 5
    order = pd.DataFrame({"active": is_active[market.index], "o": order_key(market["listing_id"], "market-dedup"),
                          "group": market["dedup_group_id"]}, index=market.index)
    keep = order.sort_values(["active", "o"], ascending=[False, True]).drop_duplicates("group").index
    collapsed = ~market.index.isin(keep)
    n["relisting_groups"] = int(market.loc[collapsed, "dedup_group_id"].nunique())
    ledger.record("market_collapse_relistings", len(market), len(keep),
                  "fix 5: one row per dedup_group_id (active listing kept if present)",
                  market.loc[collapsed, ["name", "price_pkr"]])
    market = market[~collapsed]

    # holdout
    hold = clean_df[is_hold]
    n["holdout_before_fixes"] = len(hold)
    n["holdout_dropped_junk"] = int(is_junk[hold.index].sum())
    hold = hold[~is_junk[hold.index]]
    outlier = hold["is_price_outlier"]
    n["holdout_moved_outlier"] = int(outlier.sum())
    moved = [hold[outlier]]
    hold = hold[~outlier]
    counts = comparable_window(pd.concat([market, moved[0]]))

    def window(row) -> int:
        return sum(counts[k] for k in window_keys(row.make, row.model, row.year))

    moved_comparables = 0
    while True:  # moving a row to market data only adds comparables, so this converges
        failing = [r for r in hold.sort_values("listing_id").itertuples() if window(r) < MIN_COMPARABLES]
        if not failing:
            break
        first = failing[0]
        moved.append(hold.loc[[first.Index]])
        hold = hold.drop(index=first.Index)
        counts[(first.make, first.model, first.year)] += 1
        moved_comparables += 1
    n["holdout_moved_comparables"] = moved_comparables
    market = pd.concat([market, *moved])
    ledger.record("holdout_after_fixes", n["holdout_before_fixes"], len(hold),
                  "junk rows dropped; new outliers and rows without comparables moved to market data")
    return market, hold


OUTPUT_COLUMNS = [
    "listing_id", "name", "make", "model", "variant", "year", "car_age",
    "price_pkr", "price_lakh", "price_band", "is_price_outlier",
    "mileage_km", "is_mileage_suspect", "fuel", "transmission", "engine_cc", "battery_kwh",
    "assembly", "body_type", "color_raw", "color_base", "city", "registered_in",
    "features", "dedup_group_id",
]
REQUIRED_COLUMNS = [
    "listing_id", "name", "make", "model", "year", "car_age", "price_pkr", "price_lakh",
    "price_band", "is_price_outlier", "mileage_km", "is_mileage_suspect", "fuel", "transmission",
    "assembly", "color_raw", "color_base", "city", "registered_in", "features", "dedup_group_id",
]


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df[OUTPUT_COLUMNS].sort_values("listing_id").reset_index(drop=True)
    for col in ["make", "model", "variant", "name", "fuel", "transmission", "assembly",
                "body_type", "color_raw", "color_base", "city", "registered_in", "price_band"]:
        out[col] = out[col].astype("string")
    out["features"] = out["features"].map(list)
    forbidden = {"url", "Ad Reference", "Owner nam"}
    assert not forbidden & set(out.columns)
    return out


# --------------------------------------------------------------------------- report
def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        if isinstance(v, (float, np.floating)):
            return f"{v:,.1f}"
        return str(v).replace("|", "\\|")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def dist_table(frames: dict[str, pd.DataFrame], col: str, top: int | None = None,
               order: list | None = None) -> str:
    counts = pd.concat({k: v[col].astype(str).value_counts() for k, v in frames.items()}, axis=1).fillna(0)
    counts = counts.astype(int)
    if order is not None:
        counts = counts.reindex([o for o in order if o in counts.index])
    else:
        counts = counts.sort_values(list(frames)[0], ascending=False)
    if top is not None and len(counts) > top:
        rest = counts.iloc[top:].sum().rename(f"(other {len(counts) - top})")
        counts = pd.concat([counts.iloc[:top], rest.to_frame().T])
    out = pd.DataFrame({col: counts.index})
    for k in frames:
        total = max(len(frames[k]), 1)
        out[k] = [f"{n:,} ({n / total:.1%})" for n in counts[k]]
    return md_table(out)


def year_bucket(year: pd.Series) -> pd.Series:
    bins = [0, 1979, 1989, 1999, 2004, 2009, 2014, 2019, 2026]
    labels = ["<=1979", "1980s", "1990s", "2000-04", "2005-09", "2010-14", "2015-19", "2020+"]
    return pd.cut(year, bins=bins, labels=labels).astype(str)


def write_report(path: Path, ledger: Ledger, clean_df: pd.DataFrame,
                 outputs: dict[str, pd.DataFrame], parse_issues: pd.DataFrame) -> None:
    n = ledger.notes
    hold, active, market = outputs["eval_holdout"], outputs["active_listings"], outputs["market_data"]
    frames = {"clean": clean_df, "market_data": market, "eval_holdout": hold, "active_listings": active}
    L: list[str] = []
    add = L.append

    add("# Mandi AI - data report\n")
    add("Generated by `python data/preprocess.py` from `data/raw/pakwheels.csv` "
        "(a copy of `data/PakWheels Dataset.csv`). Deterministic: re-running produces identical files.\n")
    add(f"**Price date: {PRICE_DATE_YEAR}.** All prices are treated as of {PRICE_DATE_YEAR}, the snapshot "
        f"date (`PRICE_DATE_YEAR` in `db/config.py`). Pricing reports say \"{PRICE_BASIS}\".\n")

    add("## Outputs\n")
    add(md_table(pd.DataFrame([
        {"file": "data/processed/market_data.parquet", "rows": len(market),
         "purpose": "pricing comparables: clean rows except the holdout, junk rows and repeat "
                    "relistings (includes every active listing)"},
        {"file": "data/processed/active_listings.parquet", "rows": len(active),
         "purpose": "read-only snapshot listings the buyer agent searches (subset of market_data)"},
        {"file": "data/processed/eval_holdout.parquet", "rows": len(hold),
         "purpose": "pricing-agent test set, never used as comparables"},
        {"file": "data/processed/parse_issues.csv", "rows": len(parse_issues),
         "purpose": "names that did not parse cleanly"},
    ])))
    add("")

    add("## Row counts per step\n")
    add(md_table(pd.DataFrame(ledger.steps)))
    add(f"\nClean rows after all steps: **{len(clean_df):,}** "
        f"({len(clean_df) / n['raw_rows']:.1%} of {n['raw_rows']:,} raw rows).\n")

    add("## Decisions\n")
    add("### Privacy\n")
    add("- `Owner nam` is never loaded (`usecols` excludes it), so it can't appear in any output, log or report.")
    add("- `url` and `Ad Reference` are used only internally (city, make/model slug, dedup) and are "
        "not written to any output. `parse_issues.csv` contains only the make-model part of the slug "
        "(e.g. `suzuki-wagon-r`), not the URL or ad ID.")
    add("- `listing_id` is `ML-` plus a SHA-256 hash of the ad's content columns. It is stable across "
        "runs and can't be reversed to a PakWheels ad ID.\n")

    add("### Duplicates (before the split)\n")
    add(f"- **Duplicated ad IDs:** {n['dup_ad_groups']} ad IDs appeared twice (different prices/variants). "
        "The last occurrence in file order is kept.")
    reposts = next(s for s in ledger.steps if s["step"] == "dedup_reposts")["dropped"]
    add(f"- **Reposts:** {reposts} rows dropped from {n['repost_groups']} groups of rows identical "
        "except ad ID/URL/owner; the first row in file order is kept per group. In "
        f"{n['repost_groups_city_differs']} of these groups the URL city differed between copies. "
        "The first copy's city is kept.")
    vc = clean_df["dedup_group_id"].value_counts()
    add(f"- **`dedup_group_id`** is a looser same-vehicle key: name, year, mileage, city, colour, engine "
        "and transmission, with price excluded. It catches relistings of the same car at a new price. "
        f"{int((vc > 1).sum()):,} such groups ({int(vc[vc > 1].sum()):,} rows) exist and are kept in "
        "market data. A holdout row must be the only member of its group, so no holdout row "
        "shares a group with any market row. Active listings take at most one row per group.\n")

    add("### Price\n")
    add("- `PKR N lacs` x 100,000; `PKR N crore` x 10,000,000, using exact decimal arithmetic "
        "(e.g. 23.9 lacs = 2,390,000). Result is integer `price_pkr`; `price_lakh` = price_pkr / 100,000 (2 dp).")
    add(f"- Dropped for no usable price: {', '.join(f'{k!s}: {v:,}' for k, v in n['price_bad_values'].items())}. "
        "This is fewer than the 853 in the raw file because some were duplicates removed earlier.")
    add(f"- Price bands (lakh): {', '.join(PRICE_BAND_LABELS)}.\n")

    add("### Year\n")
    add(f"- Kept {YEAR_MIN}-{YEAR_MAX}; 1950s-60s classics kept. Dropped: "
        + ", ".join(f"{r.nam} ({r.Year})" for r in ledger.drops.get("drop_year_range", pd.DataFrame(
            columns=["nam", "Year"])).itertuples()) + ".")
    add(f"- The trailing year is stripped from the name. `car_age` = {REFERENCE_YEAR} - year. "
        f"{REFERENCE_YEAR} is a fixed constant, so the output does not change with the run date.\n")

    add("### Name parsing (make / model / variant)\n")
    add("- Every listing URL contains a make-model slug, e.g. `/used-cars/suzuki-wagon-r-2019-for-sale-in-...`. "
        "The slug equals the slugified first k words of the name, which marks where the model ends. "
        "The make comes from the longest matching prefix in a curated list of "
        f"{len(set(m for m, _ in MAKES.values()))} makes (`MAKES` in `preprocess.py`). "
        "The remaining words are the variant (null if empty).")
    add("- Canonical makes: `Mercedes` / `Mercedes Benz` -> **Mercedes-Benz**; `KIA` -> **Kia**; "
        "`Range Rover ...` -> make **Land Rover**, model `Range Rover <X>` (e.g. `Range Rover Sport`); "
        "repeated spaces collapsed (`Power  Mini Bus` -> `Power Mini Bus`).")
    add("- When a model is spelled differently across rows, the most common spelling is used.")
    add("- `name` = canonical `make model variant` with the year removed (e.g. `KIA Sportage FWD 2021` -> "
        "`Kia Sportage FWD`), so the display name always agrees with the make and model columns.")
    issue_counts = parse_issues["issue"].value_counts()
    add(f"- Parse issues logged to `parse_issues.csv`: {len(parse_issues)} rows "
        f"({', '.join(f'{k}: {v}' for k, v in issue_counts.items()) or 'none'}). "
        f"Rows where slug and name disagree: "
        f"{int((parse_issues['issue'] == 'name does not start with URL make-model slug').sum())}. "
        f"Rows dropped as unparseable: {ledger.steps[[s['step'] for s in ledger.steps].index('drop_unparsed_name')]['dropped']}. "
        "Rows with the generic model `Other` are kept. With so few rows per year they never qualify "
        "for the holdout.\n")
    add("**Final make list (clean data):**\n")
    makes = clean_df["make"].value_counts().reset_index()
    makes.columns = ["make", "rows"]
    add(md_table(makes))
    add("")

    add("### Engine / fuel\n")
    add(f"- Electric cars kept: {n['ev_rows']:,} rows have engine size in kWh. They get "
        f"`battery_kwh` and a null `engine_cc`. Fuel 'electric' and kWh rows match exactly "
        f"(mismatches: {n['ev_fuel_mismatch']}).")
    eng = ledger.drops.get("drop_engine_range", pd.DataFrame(columns=["nam", "Engine Capacity"]))
    cc = eng["Engine Capacity"].str.extract(r"([\d.]+)")[0].astype(float)
    add(f"- Non-electric rows with engine_cc < {ENGINE_CC_MIN} or > {ENGINE_CC_MAX:,} dropped: "
        f"{len(eng)} ({int((cc < ENGINE_CC_MIN).sum())} too small, {int((cc > ENGINE_CC_MAX).sum())} too large). "
        "Most look like data-entry errors (an extra digit, or a placeholder value). Examples:")
    add("")
    add(md_table(eng.head(10).rename(columns={"nam": "name", "Engine Capacity": "engine"})))
    add("\n- `fuel` lowercased; `assembly` in {local, imported}; `transmission` in {automatic, manual}; "
        "`body_type` 'N/A' -> null.\n")

    add("### Mileage\n")
    add(f"- No rows outside {MILEAGE_MIN:,}-{MILEAGE_MAX:,} km. Low-mileage rows are kept.")
    add(f"- `is_mileage_suspect` = car_age >= {SUSPECT_MIN_AGE} and mileage_km < {SUSPECT_MILEAGE_KM:,}: "
        f"**{int(clean_df['is_mileage_suspect'].sum()):,}** rows "
        f"({int(active['is_mileage_suspect'].sum())} in active listings, "
        f"{int(hold['is_mileage_suspect'].sum())} in holdout).\n")

    add("### City and registration\n")
    add("- `city` = city in the listing URL (where the car is for sale). Display names in title case.")
    add(f"- Cities with < {CITY_STRAT_MIN} clean listings are grouped as `other` **for stratification only**; "
        f"the real city is kept in the data. {clean_df['city_group'].nunique() - 1} cities are stratified "
        f"individually; {int((clean_df['city_group'] == 'other').sum()):,} rows fall in `other`.")
    add("- Only true spelling variants of the same place are merged. Neighbourhoods "
        "(e.g. Hayatabad, Chaklala, Shahdara) and nearby towns (Shorkot vs Shorkot Cantt) are kept separate. "
        "Every merge and display fix:\n")
    add(md_table(n["city_merges"].rename(columns={"raw": "URL value", "canonical": "city"})))
    add("\n- `Province` is renamed to `registered_in`. Province names stay provinces (Punjab, Sindh); "
        "city names use the same canonical names as `city`; `Un-Registered` -> `unregistered`; "
        "the raw value `Other` -> `Unspecified`. Every value that changed:\n")
    reg = n["registration_map"]
    reg = reg[reg["Province"] != reg["registered_in"]].sort_values("rows", ascending=False)
    add(md_table(reg.rename(columns={"Province": "raw Province"})))
    add("\n- Note: `Adda Jahan Khan` appears as the registration of "
        f"{int((clean_df['registered_in'] == 'Adda Jahan Khan').sum())} cars, far more than such a small "
        "place would explain. It may be a default value on the source site. It is kept as-is.\n")

    add("### Colour and features\n")
    add("- `color_raw` keeps the original text; `color_base` maps it to one of "
        f"{', '.join(COLOR_BASES)}. The last colour word wins ('Bluish Black' -> black). 'Pearl', "
        "'Snow' and similar words count only when no colour word is present.")
    other_top = clean_df.loc[clean_df["color_base"] == "other", "color_raw"].value_counts().head(8)
    add(f"- Most common raw colours mapped to `other`: {', '.join(f'{k} ({v})' for k, v in other_top.items())}.")
    add("- `features` is parsed into a sorted list of strings (null -> empty list).\n")

    add("### Price outliers (flagged, not dropped; audit fix 3)\n")
    add(f"- Rows outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR] of their group get `is_price_outlier`. The group is "
        f"make+model+variant+year when it has >= {OUTLIER_MIN_VARIANT_GROUP} rows "
        f"({n['outlier_groups_variant']:,} groups, {n['outlier_rows_variant']:,} rows), otherwise "
        f"make+model+year with >= {OUTLIER_MIN_GROUP} rows ({n['outlier_rows_fallback']:,} rows; also every row "
        f"without a variant). {n['outlier_rows_unjudged']:,} rows are in groups too small to judge. Quartiles "
        "exclude junk rows (fix 4).")
    add(f"- Why {OUTLIER_MIN_VARIANT_GROUP}: variants of one model differ a lot in price (a Corolla GLi vs "
        "an Altis Grande), so a model-level group flags every top or base variant. Below "
        f"{OUTLIER_MIN_VARIANT_GROUP} rows the quartiles of a variant group are too noisy, so the model-level group "
        "is the better reference.")
    add(f"- Flagged: **{int(clean_df['is_price_outlier'].sum()):,}** ({n['outlier_low']:,} low, "
        f"{n['outlier_high']:,} high), was {n['outliers_before']:,} under the make+model+year rule. In outputs: "
        f"market_data {int(market['is_price_outlier'].sum()):,}, active_listings "
        f"{int(active['is_price_outlier'].sum())}, eval_holdout {int(hold['is_price_outlier'].sum())}.")
    add(f"- The split itself still uses the original make+model+year flag ({n['selection_outliers']:,} rows), "
        "so the holdout draw and the active listings are unchanged. The new label differs from the old one "
        f"on {n['outlier_label_flips_active']} active listings; it is a label only and is never loaded into "
        "`listings`.\n")

    add("## Audit fixes to market data\n")
    add("Applied after the split, to market data and the holdout only. Active listings are never "
        "dropped or edited: their descriptions and embeddings depend on them.\n")
    add("### Junk rows (fix 4)\n")
    add(f"- `price_vs_median`: price below {JUNK_PRICE_RATIO_LOW}x or above {JUNK_PRICE_RATIO_HIGH:g}x the "
        f"make+model+year median (groups of >= {JUNK_PRICE_MIN_GROUP}), i.e. a missing or extra zero. Milder "
        "deviations are left to the outlier flag.")
    add("- `mileage_repeated_digit`: 5+ identical digits (11111, 99999, 999999).")
    add(f"- `mileage_sequential`: {', '.join(f'{v:,}' for v in sorted(SEQUENTIAL_MILEAGES))}.")
    add(f"- `mileage_per_year`: more than {JUNK_KM_PER_YEAR:,} km per year of age.")
    add("- Not junk: low prices on old cars (a 1987 Suzuki FX at 1.4 lakh is real), round mileages "
        "(100,000 km appears thousands of times) and near-zero odometers on old cars, which stay "
        "visible as `is_mileage_suspect` (D8).\n")
    add(md_table(n["junk_rules"]))
    add(f"\nActive listings that match a rule are kept in active_listings and market_data "
        f"({len(n['junk_active'])}):\n")
    add(md_table(n["junk_active"]))
    add("\n### Repeat relistings (fix 5)\n")
    collapse = next(s for s in ledger.steps if s["step"] == "market_collapse_relistings")
    add(f"- market_data keeps one row per `dedup_group_id`: {n['relisting_groups']:,} groups collapsed, "
        f"{collapse['dropped']:,} rows dropped. The row kept is the active listing if the group has one, "
        "otherwise the first in a seeded hash order (so the choice doesn't favour the higher or lower price).\n")
    add("### Holdout\n")
    add(f"- {n['holdout_before_fixes']} drawn -> **{len(hold)}** after fixes: {n['holdout_dropped_junk']} dropped "
        f"as junk, {n['holdout_moved_outlier']} moved to market_data as outliers under the new rule, "
        f"{n['holdout_moved_comparables']} moved for having fewer than {MIN_COMPARABLES} comparables left. "
        "The holdout is not refilled.")
    add(f"- market_data: {n['market_before_fixes']:,} -> {len(market):,} rows.\n")

    add("## Split\n")
    add(f"### eval_holdout ({HOLDOUT_N} drawn, {len(hold)} after the audit fixes)\n")
    add(f"- Eligible pool: {n['holdout_eligible']:,} rows. Excluded: price outlier ({n['holdout_excluded_outlier']:,}); "
        f"shares a `dedup_group_id` with another row ({n['holdout_excluded_group']:,}); "
        f"fewer than {MIN_COMPARABLES} other rows with the same make+model and year +-1 "
        f"({n['holdout_excluded_comparables']:,}). Some rows fail more than one test.")
    add("- Stratified by make and price band using systematic sampling over rows sorted by make, then "
        "price band, then a seeded hash. Each pick is checked so that, after all holdout rows are "
        f"removed, every holdout car still has >= {MIN_COMPARABLES} comparables in market_data. "
        f"Picks moved to the next row by this check: {n['holdout_skipped_for_comparables']}.\n")
    add("### active_listings (~3,000)\n")
    add("- Drawn from the clean rows outside the holdout (before the audit fixes), at most one row per "
        "`dedup_group_id`. Stratified by make, city group "
        "and price band (nested, systematic sampling).")
    add(f"- Popular models get a floor of {POPULAR_MIN_ACTIVE} rows each. The main sample is shrunk to "
        f"{n['active_systematic_n']:,} so that the total stays at {len(active):,}. "
        f"Top-ups: {', '.join(f'{k} +{v}' for k, v in n['active_popular_topups'].items()) or 'none'}.")
    add("- Active listings are also in market_data, as specified. A pricing agent valuing an active "
        "listing should exclude its own `listing_id` from comparables.\n")
    pop = pd.DataFrame([{"model": f"{mk} {mo}",
                         "active": int(((active['make'] == mk) & (active['model'] == mo)).sum()),
                         "market_data": int(((market['make'] == mk) & (market['model'] == mo)).sum())}
                        for mk, mo in POPULAR_MODELS])
    add(md_table(pop))
    add("")

    add("## Distributions\n")
    add("### Make (top 15)\n")
    add(dist_table(frames, "make", top=15))
    add("\n### City (top 15)\n")
    add(dist_table(frames, "city", top=15))
    add("\n### Model year\n")
    yb = {k: v.assign(year_bucket=year_bucket(v["year"])) for k, v in frames.items()}
    add(dist_table(yb, "year_bucket", order=["<=1979", "1980s", "1990s", "2000-04", "2005-09",
                                              "2010-14", "2015-19", "2020+"]))
    add("\n### Price band\n")
    add(dist_table(frames, "price_band", order=PRICE_BAND_LABELS))
    add("\n### Price summary (PKR lakh)\n")
    rows = []
    for k, v in frames.items():
        q = v["price_lakh"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        rows.append({"file": k, "min": v["price_lakh"].min(), "p5": q[0.05], "p25": q[0.25],
                     "median": q[0.5], "p75": q[0.75], "p95": q[0.95], "max": v["price_lakh"].max()})
    add(md_table(pd.DataFrame(rows)))
    add("\n### Transmission / fuel\n")
    add(dist_table(frames, "transmission"))
    add("")
    add(dist_table(frames, "fuel"))
    add("\n## Reproducibility\n")
    add(f"- Seed `{SEED}` is used as the salt of the SHA-256 sampling order. Each row's position depends "
        "only on its own `listing_id`, so the order does not depend on row order or library versions.")
    add("- No wall-clock time is used. Outputs are sorted by `listing_id` and fully overwritten on each run.")
    add("- Tests: `python -m pytest tests/test_preprocess.py`.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def run(raw_path: Path = RAW_PATH, out_dir: Path = OUT_DIR, with_report: bool = True) -> dict:
    ledger = Ledger()
    raw = load_raw(raw_path, ledger)
    deduped = deduplicate(raw, ledger)
    clean_df, parse_issues = clean(deduped, ledger)
    assert clean_df["listing_id"].is_unique, "listing_id collision"

    city_counts = clean_df["city"].value_counts()
    big_cities = set(city_counts[city_counts >= CITY_STRAT_MIN].index) - {"Unspecified"}
    clean_df["city_group"] = clean_df["city"].where(clean_df["city"].isin(big_cities), "other")

    # The split uses the original outlier rule, so active listings never change; the audit
    # fixes are applied to market data and the holdout afterwards.
    holdout_idx = select_holdout(clean_df, ledger)
    active_idx = select_active(clean_df.drop(index=holdout_idx), ledger)
    market, holdout = apply_market_fixes(clean_df, holdout_idx, active_idx, ledger)
    active = clean_df.loc[active_idx]

    outputs = {"eval_holdout": finalize(holdout), "active_listings": finalize(active),
               "market_data": finalize(market)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False, engine="pyarrow")
    parse_issues.sort_values(["issue", "name"]).to_csv(out_dir / "parse_issues.csv", index=False,
                                                       encoding="utf-8", lineterminator="\n")
    if with_report:
        write_report(out_dir / "data_report.md", ledger, clean_df, outputs, parse_issues)
    log.info("wrote %s", ", ".join(f"{k}={len(v)}" for k, v in outputs.items()))
    return {"ledger": ledger, "clean": clean_df, "outputs": outputs, "parse_issues": parse_issues}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args.raw, args.out)


if __name__ == "__main__":
    main()
