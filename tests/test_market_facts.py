"""data/build_market_facts.py: computed market snapshot sections for the car notes."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT))
import build_market_facts as bmf  # noqa: E402

needs_market = pytest.mark.skipif(not bmf.MARKET_PATH.exists(),
                                  reason="market_data.parquet not built (run data/preprocess.py)")


def toy_market() -> pd.DataFrame:
    rows = []
    for year, price, n in [(2025, 100, 30), (2024, 90, 30), (2023, 81, 30), (2022, 72.9, 30), (2010, 20, 5)]:
        for i in range(n):
            rows.append({"make": "Toyota", "model": "Corolla", "year": year,
                         "price_pkr": int(price * 100_000), "mileage_km": 10_000 * (2026 - year) + i,
                         "city": "Lahore" if i % 3 else "Karachi", "assembly": "local",
                         "transmission": "manual" if i % 2 else "automatic", "fuel": "petrol"})
    return pd.DataFrame(rows)


def test_depreciation_recovers_a_constant_rate():
    facts = bmf.model_facts(toy_market(), "Toyota", "Corolla")
    dep = facts["depreciation"]
    assert dep["available"] and dep["pct_per_year"] == pytest.approx(10.0, abs=0.2)
    assert (dep["from_year"], dep["to_year"], dep["model_years_used"]) == (2022, 2025, 4)


def test_small_years_left_out_and_shares_add_up():
    facts = bmf.model_facts(toy_market(), "Toyota", "Corolla")
    assert [r["year"] for r in facts["price_by_model_year"]] == [2025, 2024, 2023, 2022]
    for key in ("assembly_pct", "transmission_pct", "fuel_pct"):
        assert sum(facts[key].values()) == pytest.approx(100, abs=0.2)
    assert facts["top_cities"][0]["city"] == "Lahore"


def test_too_few_years_means_no_depreciation_figure():
    df = toy_market()
    facts = bmf.model_facts(df[df["year"] >= 2024], "Toyota", "Corolla")
    assert not facts["depreciation"]["available"]
    assert "not computed" in bmf.render_section(facts)


def test_fill_note_replaces_only_between_markers():
    note = f"# X\n\n## Market snapshot (2025)\n\n{bmf.BEGIN}\nold\n{bmf.END}\n\n## Strengths\n- a\n"
    out = bmf.fill_note(note, "new")
    assert out == note.replace("old", "new")
    assert bmf.fill_note(out, "new") == out
    with pytest.raises(ValueError):
        bmf.fill_note("# no markers\n", "new")


def test_models_list_is_the_approved_26():
    models = bmf.load_models()
    names = {(m["make"], m["model"]) for m in models}
    assert len(models) == 26 == len(names)
    assert ("Suzuki", "Khyber") not in names
    assert {("Toyota", "Fortuner"), ("Hyundai", "Tucson"), ("Toyota", "Corolla")} <= names
    for m in models:
        assert m["slug"] == re.sub(r"[^a-z0-9]+", "-", f"{m['make']} {m['model']}".lower()).strip("-")


@needs_market
def test_committed_outputs_are_current():
    """Notes and market_facts.json match what the script computes from the parquet."""
    assert bmf.main(["--check"]) == 0


@needs_market
def test_facts_json_has_every_model_and_no_eval_labels():
    data = json.loads(bmf.FACTS_PATH.read_text(encoding="utf-8"))
    assert set(data["models"]) == {m["slug"] for m in bmf.load_models()}
    text = bmf.FACTS_PATH.read_text(encoding="utf-8")
    assert "is_price_outlier" not in text and "dedup_group_id" not in text
    assert "is_price_outlier" not in bmf.COLUMNS and "dedup_group_id" not in bmf.COLUMNS


def test_sources_md_lists_every_note_source():
    sources_md = (ROOT / "knowledge" / "SOURCES.md").read_text(encoding="utf-8")
    for path in (ROOT / "knowledge" / "cars").glob("*.md"):
        fm = yaml.safe_load(path.read_text(encoding="utf-8").split("---")[1])
        for s in fm["sources"]:
            assert s["url"] in sources_md, (path.name, s["url"])
            assert s["license"] and s["accessed"]
            assert "pakwheels" not in s["url"].lower()
