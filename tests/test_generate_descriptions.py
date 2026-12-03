"""Offline tests for data/generate_descriptions.py (no API calls; a fake client stands in).

Run: python -m pytest tests/test_generate_descriptions.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

_spec = importlib.util.spec_from_file_location("generate_descriptions",
                                               ROOT / "data" / "generate_descriptions.py")
gd = importlib.util.module_from_spec(_spec)
sys.modules["generate_descriptions"] = gd
_spec.loader.exec_module(gd)

CITIES = {"Lahore", "Karachi", "Islamabad", "Rawalpindi", "Peshawar", "Faisalabad", "Multan",
          "Kasur", "Pindi"}


def make_row(**overrides) -> dict:
    row = {
        "listing_id": "ML-test", "name": "Toyota Corolla GLi 1.3 VVTi", "make": "Toyota",
        "model": "Corolla", "variant": "GLi 1.3 VVTi", "year": 2016,
        "price_pkr": 3_486_000, "price_lakh": 34.86, "mileage_km": 99_000,
        "transmission": "manual", "fuel": "petrol", "engine_cc": 1300, "battery_kwh": None,
        "assembly": "local", "body_type": "Sedan", "color_raw": "Silver", "city": "Lahore",
        "registered_in": "Lahore", "features": ["Air Conditioning", "Power Steering"],
        "length": "short",
    }
    row.update(overrides)
    return row


# --------------------------------------------------------------------------- style + details
@pytest.fixture(scope="module")
def active_rows() -> list[dict]:
    path = PROCESSED / "active_listings.parquet"
    if not path.exists():
        pytest.skip("run data/preprocess.py first")
    return gd.clean_rows(pd.read_parquet(path))


def test_style_is_deterministic_and_varied(active_rows):
    ids = [r["listing_id"] for r in active_rows]
    assert [gd.assign_style(i) for i in ids[:50]] == [gd.assign_style(i) for i in ids[:50]]
    n = len(ids)
    for key, options in [("language", gd.LANGUAGES), ("length", gd.LENGTHS), ("seller", gd.SELLER_TYPES)]:
        counts = Counter(gd.assign_style(i)[key] for i in ids)
        for option, weight in options:
            assert abs(counts[option] / n - weight) < 0.05, (key, option, counts[option] / n)


def test_details_never_contradict_the_row(active_rows):
    groups = {d: g for r in active_rows for d, g in gd.candidate_details(r) if g}
    for row in active_rows:
        length = gd.assign_style(row["listing_id"])["length"]
        details = gd.pick_details(row, length)
        lo, hi = gd.DETAIL_COUNT[length]
        assert len(details) <= hi
        used_groups = [groups[d] for d in details if d in groups]
        assert len(used_groups) == len(set(used_groups)), details
        if row["registered_in"] == "unregistered":
            assert "token tax paid up to date" not in details
            assert "documents complete and clear" not in details
        else:
            assert "fresh import, not yet registered" not in details
        if row["fuel"] == "electric":
            assert not any("engine" in d or d == "battery recently replaced" for d in details)
        if gd.DETAILS_AGE_BASE_YEAR - row["year"] > 15:
            assert "first owner" not in details
        if row["assembly"] == "local":
            assert "auction sheet available" not in details
        if "Air Conditioning" not in row["features"]:
            assert not any(d.startswith("AC ") for d in details)


def test_facts_hash_changes_with_facts():
    row = make_row()
    a = gd.listing_facts(row)
    b = gd.listing_facts(make_row(mileage_km=120_000))
    assert gd.facts_hash(a) == gd.facts_hash(gd.listing_facts(row))
    assert gd.facts_hash(a) != gd.facts_hash(b)


# --------------------------------------------------------------------------- validator
@pytest.mark.parametrize("text", [
    "2016 Corolla GLi, 99k km driven, manual, Lahore registered. Price 34.86 lakh.",
    "Corolla 2016 model, 99,000 km chali hai. Lahore number, gari family use mein rahi.",
    "Gari 1 lakh km se thori kam chali hai, koi kasur nahi. Serious buyers rabta karein.",
    "Toyota Corolla GLi 1.3 VVTi for sale in Lahore. 1300cc petrol, AC chilled.",
    "Silver colour, power steering, documents clear. Price slightly negotiable.",
])
def test_validator_accepts_consistent_text(text):
    assert gd.check_description(text, make_row(), CITIES) == []


@pytest.mark.parametrize("text, fragment", [
    ("2018 model Corolla in great shape", "year 2018"),
    ("Only 50,000 km driven", "mileage"),
    ("1 lakh 20 hazar km chali hai", "mileage"),
    ("Smooth automatic gearbox", "automatic"),
    ("Car is parked in Karachi", "Karachi"),
    ("Pindi mein available hai", "Pindi"),
    ("Diesel engine, very economical", "diesel"),
    ("Powerful 1800cc engine", "engine"),
    ("Demand 40 lakh", "price"),
    ("Call 0300-1234567 for details", "contact"),
    ("Imported car in mint condition", "imported"),
    ("Unregistered, fresh car", "unregistered"),
    ("Excellent condition with all features", "condition claim"),
    ("Gari bilkul mint hai", "condition claim"),
    ("Gari bohot achi condition mein hai", "condition claim"),
    ("Zabardast gari hai", "condition claim"),
])
def test_validator_catches_contradictions(text, fragment):
    errors = gd.check_description(text, make_row(), CITIES)
    assert errors and any(fragment.lower() in e.lower() for e in errors), errors


def test_validator_special_cases():
    # Model names that look like years or fuels are not flagged.
    peugeot = make_row(name="Peugeot 2008 Allure", make="Peugeot", model="2008", variant="Allure",
                       year=2022, transmission="automatic", assembly="local")
    assert gd.check_description("Peugeot 2008 Allure 2022, automatic, Lahore.", peugeot, CITIES) == []
    # Unregistered cars must not claim a registration city.
    unreg = make_row(registered_in="unregistered", assembly="imported", city="Karachi")
    assert gd.check_description("Fresh import, not yet registered, Karachi.", unreg, CITIES) == []
    assert gd.check_description("Karachi registered, imported.", unreg, CITIES)
    # A known city inside the car's own city name is not a different city.
    bhattian = make_row(city="Pindi Bhattian", registered_in="Punjab")
    assert gd.check_description("Corolla for sale in Pindi Bhattian.", bhattian, CITIES) == []
    assert gd.check_description("Pindi Bhattian mein hai, Lahore se bhi dekh sakte hain.",
                                bhattian, CITIES)
    # Electric cars: no cc, no petrol.
    ev = make_row(fuel="electric", engine_cc=None, battery_kwh=71.0, transmission="automatic")
    assert gd.check_description("Electric, 71 kWh battery, automatic.", ev, CITIES) == []
    assert gd.check_description("Petrol backup, 1300cc", ev, CITIES)
    # Condition wording is fine when it is one of the listing's own details.
    engine_ok = make_row(details=["engine and gearbox in good condition"])
    assert gd.check_description("Engine aur gearbox achi condition mein hain.", engine_ok, CITIES) == []
    # One-liners must stay short.
    assert gd.check_description("word " * 30, make_row(length="one_line"), CITIES)


def test_mileage_parsing():
    assert [v for v, _ in gd.mileage_mentions("1 lakh 20 hazar km")] == [120_000]
    assert [v for v, _ in gd.mileage_mentions("99k km")] == [99_000]
    assert [v for v, _ in gd.mileage_mentions("1,20,000 kms")] == [120_000]
    assert [v for v, _ in gd.mileage_mentions("model 2016, 99,000 km")] == [99_000]
    assert [v for v, _ in gd.mileage_mentions("1.2 lakh km")] == [120_000]


# --------------------------------------------------------------------------- config + plumbing
def test_load_env_reads_file_without_overriding(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nMANDI_TEST_A=from-file\nMANDI_TEST_B='quoted'\nMANDI_TEST_C=from-file\n",
                   encoding="utf-8")
    monkeypatch.delenv("MANDI_TEST_A", raising=False)
    monkeypatch.delenv("MANDI_TEST_B", raising=False)
    monkeypatch.setenv("MANDI_TEST_C", "from-shell")
    gd.load_env(env)
    import os
    assert os.environ["MANDI_TEST_A"] == "from-file"
    assert os.environ["MANDI_TEST_B"] == "quoted"
    assert os.environ["MANDI_TEST_C"] == "from-shell"
    for k in ("MANDI_TEST_A", "MANDI_TEST_B"):
        monkeypatch.delenv(k, raising=False)


def test_placeholder_key_is_rejected_before_any_call(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", gd.KEY_PLACEHOLDER)
    cfg = gd.Config(provider="gemini", model="gemini-3.5-flash-lite", effort="low", rpm=0,
                    batch_size=10, workers=1)
    with pytest.raises(gd.FatalAPIError, match="GEMINI_API_KEY"):
        gd.make_provider(cfg)


def test_gitignore_covers_env():
    assert ".env" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()


def test_rate_limiter_spaces_requests():
    import time
    limiter = gd.RateLimiter(rpm=600)   # 0.1 s apart
    start = time.monotonic()
    for _ in range(4):
        limiter.wait()
    assert time.monotonic() - start >= 0.28


# --------------------------------------------------------------------------- end-to-end (fake API)
class FakeProvider:
    """Stands in for GeminiProvider/AnthropicProvider: writes consistent descriptions."""

    def __init__(self, bad_first: set[str] | None = None, quota_after: int | None = None):
        self.calls = 0
        self.bad_first = set(bad_first or ())
        self.quota_after = quota_after

    def generate(self, system: str, user: str) -> "gd.GenResult":
        if self.quota_after is not None and self.calls >= self.quota_after:
            raise gd.QuotaExhausted("429 quota exceeded")
        self.calls += 1
        lines = user.split("\n\n")[0].splitlines()[1:]
        listings = [json.loads(line) for line in lines]
        items = {}
        for f in listings:
            if f["listing_id"] in self.bad_first and "previous attempt" not in user:
                items[f["listing_id"]] = f"{f['model_year'] + 3} model, bilkul new"  # wrong year
            else:
                items[f["listing_id"]] = f"{f['model_year']} model, {f['mileage_km']:,} km chali hai, {f['city']}."
        return gd.GenResult(items=items, input_tokens=200 * len(listings), output_tokens=40 * len(listings))


@pytest.fixture()
def small_active(tmp_path):
    src = PROCESSED / "active_listings.parquet"
    if not src.exists():
        pytest.skip("run data/preprocess.py first")
    active = pd.read_parquet(src).head(5).drop(columns=["description", "description_source",
                                                         "description_language", "description_length"],
                                                errors="ignore")
    active_path, cache_path = tmp_path / "active_listings.parquet", tmp_path / "descriptions.jsonl"
    active.to_parquet(active_path, index=False)
    return active, active_path, cache_path


def test_quota_exhaustion_stops_cleanly_and_keeps_progress(small_active, monkeypatch):
    active, active_path, cache_path = small_active
    fake = FakeProvider(quota_after=1)
    monkeypatch.setattr(gd, "make_provider", lambda cfg: fake)
    args = ["--active", str(active_path), "--cache", str(cache_path), "--batch-size", "2",
            "--workers", "1", "--yes"]
    assert gd.main(args) == 2                      # stopped early, not crashed
    cached = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines()]
    assert len(cached) == 2                        # the one successful request was saved
    assert pd.read_parquet(active_path)["description"].notna().sum() == 2


def test_end_to_end_cache_skip_retry_and_merge(small_active, monkeypatch):
    active, active_path, cache_path = small_active
    bad = {active["listing_id"].iloc[0]}
    fake = FakeProvider(bad_first=bad)
    monkeypatch.setattr(gd, "make_provider", lambda cfg: fake)
    args = ["--active", str(active_path), "--cache", str(cache_path), "--batch-size", "10", "--workers", "1"]

    assert gd.main(args + ["--limit", "3"]) == 0
    first_calls = fake.calls
    cached = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines()]
    assert len(cached) == 3
    merged = pd.read_parquet(active_path)
    assert merged["description"].notna().sum() == 3
    assert set(merged["description_source"].dropna()) == {"synthetic"}

    # Re-run: the 3 cached rows are skipped; only the remaining 2 are generated.
    assert gd.main(args + ["--yes"]) == 0
    cached = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines()]
    assert len(cached) == 5 and len({c["listing_id"] for c in cached}) == 5
    assert fake.calls > first_calls
    calls_after = fake.calls
    assert gd.main(args + ["--yes"]) == 0          # nothing pending -> no API calls
    assert fake.calls == calls_after
    merged = pd.read_parquet(active_path)
    assert merged["description"].notna().all()
    # The listing whose first draft had the wrong year was retried and fixed.
    if bad & set(c["listing_id"] for c in cached):
        rec = next(c for c in cached if c["listing_id"] in bad)
        assert rec["attempt"] >= 2


def test_cached_descriptions_are_consistent_with_rows():
    """Every description already generated passes the validator against its current row."""
    cache_path, active_path = PROCESSED / "descriptions.jsonl", PROCESSED / "active_listings.parquet"
    if not cache_path.exists() or not active_path.exists():
        pytest.skip("no generated descriptions yet")
    active = pd.read_parquet(active_path)
    rows = {r["listing_id"]: r for r in gd.clean_rows(active)}
    cities = gd.known_city_names(PROCESSED / "market_data.parquet", active)
    cache = gd.Cache(cache_path)
    for lid, rec in cache.records.items():
        if lid in rows and rec.get("prompt_version") == gd.PROMPT_VERSION:
            row = rows[lid] | {"length": rec["length"], "details": rec["details"]}
            assert gd.check_description(rec["description"], row, cities) == [], (lid, rec["description"])
    if "description_source" in active.columns:
        has = active["description"].notna()
        assert (active.loc[has, "description_source"] == "synthetic").all()


def test_report_section_is_replaced_not_duplicated(tmp_path):
    report = tmp_path / "data_report.md"
    report.write_text("# Report\n\nbody\n", encoding="utf-8")
    first = f"{gd.REPORT_BEGIN}\n\n## Synthetic descriptions\n\nv1\n\n{gd.REPORT_END}\n"
    second = first.replace("v1", "v2")
    gd.write_report_section(report, first)
    gd.write_report_section(report, second)
    text = report.read_text(encoding="utf-8")
    assert text.count(gd.REPORT_BEGIN) == 1 and "v2" in text and "v1" not in text
    assert text.startswith("# Report\n\nbody\n")
