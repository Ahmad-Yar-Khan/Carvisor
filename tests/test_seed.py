"""Offline tests for data/seed.py and data/embed.py (no database, no API calls).

Run: python -m pytest tests/test_seed.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "data"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

seed = pytest.importorskip("seed", reason="data/seed.py needs psycopg (pip install -r requirements.txt)")
import embed  # noqa: E402

AS_OF = seed.parse_as_of(None)
EMAILS = ["a@example.com", "b@example.com", "c@example.com"]


@pytest.fixture(scope="module")
def frames():
    if not seed.ACTIVE_PATH.exists() or not seed.MARKET_PATH.exists():
        pytest.skip("run data/preprocess.py first")
    return seed.load_frames(None)


@pytest.fixture(scope="module")
def listings(frames):
    active, _ = frames
    return seed.listing_rows(active, AS_OF)


def test_default_as_of_is_snapshot_end():
    assert AS_OF.date() == seed.SNAPSHOT_END and AS_OF.year == 2025


def test_demo_users_get_allowlisted_emails():
    users = seed.demo_users(EMAILS + ["d@example.com"], AS_OF)
    assert [u["id"] for u in users] == [1, 2, 3]
    assert [u["email"] for u in users] == EMAILS
    assert all(set(u) == set(seed.USER_COLS) for u in users)
    with pytest.raises(SystemExit, match="at least 3"):
        seed.demo_users(EMAILS[:2], AS_OF)


def test_demo_email_allowlist_parsing(monkeypatch):
    from db import config
    monkeypatch.setattr(config, "load_env", lambda *a, **k: None)
    monkeypatch.setenv("DEMO_EMAIL_ALLOWLIST", " A@Example.com, b@example.com,,a@example.com ")
    assert config.demo_emails() == ["a@example.com", "b@example.com"]
    monkeypatch.setenv("DEMO_EMAIL_ALLOWLIST", "a@example.com,not-an-email")
    with pytest.raises(SystemExit, match="not-an-email"):
        config.demo_emails()
    monkeypatch.delenv("DEMO_EMAIL_ALLOWLIST")
    defaults = config.demo_emails()
    assert len(defaults) >= 3 and all(e.endswith("@example.com") for e in defaults)


def test_listing_rows_are_snapshot_rows(frames, listings):
    active, _ = frames
    assert [r["id"] for r in listings] == sorted(active["listing_id"])
    assert all(set(r) == set(seed.LISTING_COLS) for r in listings)
    assert not {"seller_id", "status", "created_at", "updated_at"} & set(seed.LISTING_COLS)
    window = pd.Timedelta(days=seed.LISTING_WINDOW_DAYS)
    assert all(AS_OF - window <= r["listed_at"] < AS_OF for r in listings)


def test_listing_dates_are_deterministic_and_independent_of_limit(frames, listings):
    active, _ = frames
    assert seed.listing_rows(active, AS_OF) == listings
    assert seed.listing_rows(active.head(20), AS_OF) == listings[:20]


def test_listing_rows_carry_no_labels(frames, listings):
    active, _ = frames
    assert {"is_price_outlier", "dedup_group_id"} <= set(active.columns)  # present in the file...
    assert not seed.FORBIDDEN_LISTING_COLS & set(listings[0])           # ...but never loaded
    assert not seed.FORBIDDEN_LISTING_COLS & set(seed.LISTING_COLS)
    assert "is_price_outlier" in seed.MARKET_COLS and "dedup_group_id" not in seed.MARKET_COLS


def test_titles():
    assert seed.make_title({"year": 2016, "make": "Toyota", "model": "Corolla", "variant": "GLi 1.3"})         == "2016 Toyota Corolla GLi 1.3"
    assert seed.make_title({"year": 2021, "make": "Toyota", "model": "Yaris Hatchback", "variant": None})         == "2021 Toyota Yaris Hatchback"


def test_holdout_never_loaded(frames):
    active, market = frames
    holdout = set(pd.read_parquet(seed.HOLDOUT_PATH, columns=["listing_id"])["listing_id"])
    assert holdout and not holdout & (set(active["listing_id"]) | set(market["listing_id"]))


def test_limit_keeps_comparables_for_loaded_models():
    if not seed.ACTIVE_PATH.exists():
        pytest.skip("run data/preprocess.py first")
    active, market = seed.load_frames(50)
    assert len(active) == 50
    assert set(zip(market["make"], market["model"])) <= set(zip(active["make"], active["model"]))


# --------------------------------------------------------------------------- embed.py
ROW = {"id": "ML-test", "title": "2016 Toyota Corolla GLi 1.3", "description": "Family car, first owner.",
       "city": "Lahore", "registered_in": "Islamabad", "mileage_km": 99_000, "transmission": "manual",
       "fuel": "petrol", "engine_cc": 1300, "battery_kwh": None, "assembly": "local",
       "body_type": "Sedan", "color_raw": "Silver", "features": ["ABS", "Sunroof"], "price_pkr": 3_486_000}


def test_embedding_text_has_key_attributes_but_no_price():
    text = embed.document_input(ROW, "gemini-embedding-2")
    assert text.startswith("title: 2016 Toyota Corolla GLi 1.3 | text: ")
    for part in ("Lahore", "registered in Islamabad", "99,000 km", "manual", "Sunroof", "first owner"):
        assert part in text
    assert "3486000" not in text and "34.86" not in text and "3,486,000" not in text


def test_embedding_text_formats():
    assert embed.query_input("white civic", "gemini-embedding-2") == "task: search result | query: white civic"
    assert embed.query_input("white civic", "gemini-embedding-001") == "white civic"
    unreg = embed.listing_content(ROW | {"registered_in": "unregistered"})
    assert "unregistered" in unreg and "registered in" not in unreg
    ev = embed.listing_content(ROW | {"fuel": "electric", "engine_cc": None, "battery_kwh": 71.0})
    assert "71 kWh battery" in ev and " cc" not in ev


def test_embedding_hash_changes_with_text_model_and_dim():
    h = embed.embedding_hash("a", "gemini-embedding-2", 768)
    assert h == embed.embedding_hash("a", "gemini-embedding-2", 768)
    assert len({h, embed.embedding_hash("b", "gemini-embedding-2", 768),
                embed.embedding_hash("a", "gemini-embedding-001", 768),
                embed.embedding_hash("a", "gemini-embedding-2", 1536)}) == 4


def test_vector_helpers():
    v = embed.normalise([3.0, 4.0])
    assert v == pytest.approx([0.6, 0.8])
    assert embed.vector_literal([0.5, -0.25]) == "[0.5,-0.25]"


def test_embedding_cache_round_trip(tmp_path):
    path = tmp_path / "cache.parquet"
    cache = embed.EmbeddingCache(path)
    assert len(cache) == 0
    cache.add({"h1": [0.6, 0.8], "h2": [1.0, 0.0]})
    cache.save()
    again = embed.EmbeddingCache(path)
    assert len(again) == 2 and "h1" in again and "nope" not in again
    assert again.get("h1") == pytest.approx([0.6, 0.8], rel=1e-6)   # stored as float32
    assert not list(tmp_path.glob("*.tmp")), "atomic save leaves no temp file"
    assert len(embed.EmbeddingCache(None)) == 0                       # --no-cache


def test_daily_quota_stops_without_retrying(monkeypatch):
    from google.genai import errors

    class FakeModels:
        calls = 0

        def embed_content(self, **kwargs):
            FakeModels.calls += 1
            raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                "message": "Quota exceeded for quotaId EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier. "
                           "Please retry in 21h41m59.08s."}})

    e = embed.Embedder.__new__(embed.Embedder)
    e.model, e.dim, e.interval, e._last = "gemini-embedding-2", 768, 0.0, 0.0
    e.client = type("C", (), {"models": FakeModels()})()
    monkeypatch.setattr(embed.time, "sleep", lambda s: pytest.fail("must not back off on a daily quota"))
    with pytest.raises(embed.QuotaExhausted, match="resets in 21h41m"):
        e.embed(["text"])
    assert FakeModels.calls == 1
