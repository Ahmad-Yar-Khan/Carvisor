"""Tests for data/preprocess.py and the files it writes to data/processed/.

Run: python -m pytest tests/test_preprocess.py
If the processed files are missing, the pipeline is run once first; if the raw file is
missing too (a fresh checkout, CI), the tests that need the data skip.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FILES = ["eval_holdout", "active_listings", "market_data"]

_spec = importlib.util.spec_from_file_location("preprocess", ROOT / "data" / "preprocess.py")
pp = importlib.util.module_from_spec(_spec)
sys.modules["preprocess"] = pp  # dataclasses need the module registered
_spec.loader.exec_module(pp)


@pytest.fixture(scope="session")
def data() -> dict[str, pd.DataFrame]:
    if not all((PROCESSED / f"{f}.parquet").exists() for f in FILES):
        # The raw PakWheels file is git-ignored (D1), so a fresh checkout such as CI has
        # neither the parquet files nor the input to build them: skip, as the other data
        # tests do.
        if not pp.RAW_PATH.exists():
            pytest.skip(f"no processed data and no raw file at {pp.RAW_PATH.relative_to(ROOT)}")
        pp.run()
    return {f: pd.read_parquet(PROCESSED / f"{f}.parquet") for f in FILES}


# --------------------------------------------------------------------------- parsers
@pytest.mark.parametrize("raw, expected", [
    ("PKR 23.9 lacs", 2_390_000),
    ("PKR 33.25 lacs", 3_325_000),
    ("PKR 1.3 lacs", 130_000),
    ("PKR 3.15 crore", 31_500_000),
    ("PKR 25 crore", 250_000_000),
    ("PKR 1,250,000", 1_250_000),
    ("Call for price", None),
    (None, None),
])
def test_parse_price(raw, expected):
    assert pp.parse_price(raw) == expected


def test_parse_engine_and_mileage():
    assert pp.parse_engine("1300 cc") == (1300, None)
    assert pp.parse_engine("71.0 kWh") == (None, 71.0)
    assert pp.parse_mileage("120,000 km") == 120_000
    assert pp.parse_mileage("786 km") == 786


@pytest.mark.parametrize("name, slug, make, model, variant", [
    ("Suzuki Wagon R VXL", "suzuki-wagon-r", "Suzuki", "Wagon R", "VXL"),
    ("Mercedes Benz C Class C180", "mercedes-benz-c-class", "Mercedes-Benz", "C Class", "C180"),
    ("Range Rover Sport Supercharged 4.2 V8", "range-rover-sport", "Land Rover", "Range Rover Sport",
     "Supercharged 4.2 V8"),
    ("Land Rover Defender 110", "land-rover-defender", "Land Rover", "Defender", "110"),
    ("KIA Sportage AWD", "kia-sportage", "Kia", "Sportage", "AWD"),
    ("Toyota Corolla Altis SR Cruisetronic 1.8", "toyota-corolla", "Toyota", "Corolla",
     "Altis SR Cruisetronic 1.8"),
    ("Honda N Box Custom GL", "honda-n-box", "Honda", "N Box", "Custom GL"),
    ("Power Mini Bus", "power-mini-bus", "Power", "Mini Bus", None),
])
def test_parse_name(name, slug, make, model, variant):
    out = pp.parse_name(name, slug)
    assert (out["make"], out["model"], out["variant"]) == (make, model, variant)
    assert out["issue"] is None


def test_place_and_colour_normalisation():
    assert pp.canonical_city("dgkhan") == "Dera Ghazi Khan"
    assert pp.canonical_city("dera-ghazi-khan") == "Dera Ghazi Khan"
    assert pp.canonical_city("nowshera-cantt") == "Nowshera"
    assert pp.canonical_city("feroz-watan") == pp.canonical_city("feroz-watwan")
    assert pp.canonical_city("kazi-ahmed") == pp.canonical_city("qazi-ahmed")
    assert pp.canonical_registration("D.G.Khan") == "Dera Ghazi Khan"
    assert pp.canonical_registration("Un-Registered") == "unregistered"
    assert pp.canonical_registration("Punjab") == "Punjab"
    assert pp.color_base("Bluish Black Pearl") == "black"
    assert pp.color_base("Graphite Grey") == "grey"
    assert pp.color_base("Snow White Pearl") == "white"
    assert pp.color_base("Unlisted") == "other"


# --------------------------------------------------------------------------- outputs
@pytest.mark.parametrize("name", FILES)
def test_required_fields_not_null(data, name):
    df = data[name]
    nulls = df[pp.REQUIRED_COLUMNS].isna().sum()
    assert nulls.sum() == 0, nulls[nulls > 0].to_dict()


@pytest.mark.parametrize("name", FILES)
def test_engine_or_battery(data, name):
    df = data[name]
    ev = df["fuel"] == "electric"
    assert df.loc[ev, "battery_kwh"].notna().all() and df.loc[ev, "engine_cc"].isna().all()
    cc = df.loc[~ev, "engine_cc"]
    assert cc.notna().all()
    assert cc.between(pp.ENGINE_CC_MIN, pp.ENGINE_CC_MAX).all()


@pytest.mark.parametrize("name", FILES)
def test_price_positive_and_consistent(data, name):
    df = data[name]
    assert (df["price_pkr"] > 0).all()
    assert ((df["price_pkr"] / 100_000).round(2) == df["price_lakh"]).all()


@pytest.mark.parametrize("name", FILES)
def test_valid_ranges_and_categories(data, name):
    df = data[name]
    assert df["year"].between(pp.YEAR_MIN, pp.YEAR_MAX).all()
    assert df["mileage_km"].between(pp.MILEAGE_MIN, pp.MILEAGE_MAX).all()
    assert "car_age" not in df.columns   # age is always derived: db.config.car_age(year)
    assert set(df["transmission"]) <= {"automatic", "manual"}
    assert set(df["assembly"]) <= {"local", "imported"}
    assert set(df["color_base"]) <= set(pp.COLOR_BASES)
    assert set(df["price_band"]) <= set(pp.PRICE_BAND_LABELS)
    assert "N/A" not in set(df["body_type"].dropna())
    suspect = (pp.car_age(df["year"]) >= pp.SUSPECT_MIN_AGE) & (df["mileage_km"] < pp.SUSPECT_MILEAGE_KM)
    assert (df["is_mileage_suspect"] == suspect).all()


@pytest.mark.parametrize("name", FILES)
def test_listing_id_unique(data, name):
    assert data[name]["listing_id"].is_unique


def test_listing_id_unique_across_holdout_and_market(data):
    ids = pd.concat([data["eval_holdout"]["listing_id"], data["market_data"]["listing_id"]])
    assert ids.is_unique


def test_no_overlap_between_holdout_and_other_files(data):
    hold = set(data["eval_holdout"]["listing_id"])
    assert not hold & set(data["market_data"]["listing_id"])
    assert not hold & set(data["active_listings"]["listing_id"])
    hold_groups = set(data["eval_holdout"]["dedup_group_id"])
    assert not hold_groups & set(data["market_data"]["dedup_group_id"])
    assert not hold_groups & set(data["active_listings"]["dedup_group_id"])


def test_split_sizes_and_active_subset(data):
    assert 480 <= len(data["eval_holdout"]) <= pp.HOLDOUT_N  # fixes prune it; below 480 needs a decision
    assert abs(len(data["active_listings"]) - pp.ACTIVE_N) <= 30
    assert set(data["active_listings"]["listing_id"]) <= set(data["market_data"]["listing_id"])
    assert data["active_listings"]["dedup_group_id"].is_unique


def test_holdout_rows_have_comparables_and_are_not_outliers(data):
    hold, market = data["eval_holdout"], data["market_data"]
    assert not hold["is_price_outlier"].any()
    counts = Counter(zip(market["make"], market["model"], market["year"]))
    for row in hold.itertuples():
        n = sum(counts[(row.make, row.model, y)] for y in (row.year - 1, row.year, row.year + 1))
        assert n >= pp.MIN_COMPARABLES, (row.make, row.model, row.year, n)


def test_popular_models_represented(data):
    active = data["active_listings"]
    for make, model in pp.POPULAR_MODELS:
        assert ((active["make"] == make) & (active["model"] == model)).sum() >= pp.POPULAR_MIN_ACTIVE


AD_URL_RE = re.compile(r"for-sale-in-[a-z-]+-\d{6,}|pakwheels\.com/+used-cars/[a-z0-9-]+-\d{6,}")


@pytest.mark.parametrize("name", FILES)
def test_no_private_or_source_identifiers(data, name):
    df = data[name]
    assert not {"url", "Ad Reference", "Owner nam", "owner", "owner_name"} & set(df.columns)
    text_cols = df.select_dtypes(include=["object", "string"]).columns.drop("features", errors="ignore")
    for col in text_cols:
        assert not df[col].astype(str).str.contains(AD_URL_RE).any(), col


def test_report_and_issue_log_have_no_listing_urls():
    for path in [PROCESSED / "data_report.md", PROCESSED / "parse_issues.csv"]:
        if path.exists():
            assert not AD_URL_RE.search(path.read_text(encoding="utf-8")), path.name


def test_pipeline_is_deterministic(tmp_path, data):
    """Re-running into a fresh directory reproduces the committed outputs exactly.
    (Only preprocess's own columns: generate_descriptions.py adds description columns later.)"""
    pp.run(out_dir=tmp_path, with_report=False)
    for name in FILES:
        fresh = pd.read_parquet(tmp_path / f"{name}.parquet")
        pd.testing.assert_frame_equal(fresh, data[name][pp.OUTPUT_COLUMNS], check_exact=True)


# --------------------------------------------------------------------------- audit fixes 3-5, 7
def test_active_listings_match_committed_descriptions(data):
    """Active listings must never change: descriptions.jsonl (committed) and the embeddings
    are keyed by these listing_ids."""
    import json
    with (PROCESSED / "descriptions.jsonl").open(encoding="utf-8") as f:
        described = {json.loads(line)["listing_id"] for line in f if line.strip()}
    assert set(data["active_listings"]["listing_id"]) == described


def test_market_has_one_row_per_relisting_group(data):
    assert data["market_data"]["dedup_group_id"].is_unique


def test_no_junk_rows_outside_active_listings(data):
    market, active = data["market_data"], set(data["active_listings"]["listing_id"])
    # Rules are judged on the full clean set, so recompute with the holdout included.
    both = pd.concat([market, data["eval_holdout"]], ignore_index=True)
    junk = pp.junk_rules(both).any(axis=1)
    assert both.loc[junk, "listing_id"].isin(active).all()


def test_junk_rules():
    df = pd.DataFrame({
        "make": ["Suzuki"] * 6, "model": ["Alto"] * 6, "year": [2020] * 6,
        "price_pkr": [2_000_000, 2_100_000, 2_050_000, 1_950_000, 21_000_000, 2_000_000],
        "mileage_km": [50_000, 11_111, 123_456, 2_000_000, 60_000, 100_000]})
    j = pp.junk_rules(df)
    assert list(j["price_vs_median"]) == [False, False, False, False, True, False]
    assert list(j["mileage_repeated_digit"]) == [False, True, False, False, False, False]
    assert list(j["mileage_sequential"]) == [False, False, True, False, False, False]
    assert list(j["mileage_per_year"]) == [False, False, False, True, False, False]  # 2M km in 6 years


def test_outliers_use_variant_group_with_fallback():
    # 8 GLi rows around 30 lakh and 8 Altis rows around 60 lakh: at model level the spread
    # is wide, but within each variant a 45 lakh GLi is clearly out of line.
    rows = [("GLi", 3_000_000 + i * 10_000) for i in range(8)] +            [("Altis", 6_000_000 + i * 10_000) for i in range(8)] + [("GLi", 4_500_000), ("XLi", 3_100_000)]
    df = pd.DataFrame({"make": "Toyota", "model": "Corolla", "year": 2018,
                       "variant": [v for v, _ in rows], "price_pkr": [p for _, p in rows]})
    ledger = pp.Ledger()
    flag = pp.flag_price_outliers(df, pd.Series(True, index=df.index), ledger)
    assert flag.iloc[16]                      # the 45 lakh GLi, judged within GLi
    assert not flag.iloc[:16].any()           # base and top variants are not outliers
    assert not flag.iloc[17]                  # lone XLi falls back to the model-level group
    assert ledger.notes["outlier_rows_fallback"] == 1


def test_price_date_is_2025():
    from db import config
    assert config.PRICE_DATE_YEAR == 2025 and config.PRICE_BASIS == "based on 2025 market data"
    assert config.car_age(2025) == 0 and config.car_age(2015) == 10
    report = PROCESSED / "data_report.md"
    if report.exists():
        assert "Price date: 2025" in report.read_text(encoding="utf-8")
