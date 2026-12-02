"""Offline tests for data/seed.py and data/embed.py (no database, no API calls).

Run: python -m pytest tests/test_seed.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "data"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

seed = pytest.importorskip("seed", reason="data/seed.py needs psycopg (pip install -r requirements.txt)")
import embed  # noqa: E402

AS_OF = seed.parse_as_of("2026-12-01")


@pytest.fixture(scope="module")
def frames():
    if not seed.ACTIVE_PATH.exists() or not seed.MARKET_PATH.exists():
        pytest.skip("run data/preprocess.py first")
    return seed.load_frames(None)


@pytest.fixture(scope="module")
def built(frames):
    active, _ = frames
    styles = seed.load_seller_styles()
    users, assignment = seed.build_users(active, styles, AS_OF)
    listings = seed.listing_rows(active, users, assignment, AS_OF)
    return active, users, assignment, listings


def test_user_counts(built):
    _, users, _, _ = built
    roles = Counter(u.role for u in users)
    assert abs(roles["seller"] - seed.TARGET_SELLERS) <= 25
    assert roles["buyer"] == seed.N_BUYERS and roles["moderator"] == 3
    bad = sum(u.bad_history for u in users)
    assert abs(bad / roles["seller"] - seed.BAD_HISTORY_SHARE) < 0.01
    assert [u.id for u in users] == list(range(1, len(users) + 1))


def test_every_listing_has_a_seller_in_its_city(built):
    active, users, assignment, listings = built
    by_id = {u.id: u for u in users}
    assert set(assignment) == set(active["listing_id"])
    for row in listings:
        seller = by_id[row["seller_id"]]
        assert seller.role == "seller" and seller.city == row["city"]
        assert row["created_at"] >= seller.created_at
        assert AS_OF - pd.Timedelta(days=seed.LISTING_WINDOW_DAYS) <= row["created_at"] <= AS_OF
    assert all(u.listings for u in users if u.role == "seller"), "every seller has a listing"


def test_dealer_style_listings_go_to_dealers(built):
    _, users, _, listings = built
    styles = seed.load_seller_styles()
    by_id = {u.id: u for u in users}
    for row in listings:
        assert by_id[row["seller_id"]].seller_type == styles.get(row["id"], "private")


def test_new_bad_history_accounts_list_after_signup(built):
    _, users, _, listings = built
    new = {u.id: u for u in users if u.bad_history and u.account_age_days < 7}
    assert new
    for row in listings:
        if row["seller_id"] in new:
            assert row["created_at"] >= new[row["seller_id"]].created_at


def test_phones_are_fake_and_unique(built):
    _, users, _, _ = built
    phones = [u.phone for u in users]
    assert len(set(phones)) == len(phones)
    assert all(re.fullmatch(r"039\d-\d{7}", p) for p in phones)


def test_seeding_is_deterministic(frames, built):
    active, users, assignment, listings = built
    users2, assignment2 = seed.build_users(active, seed.load_seller_styles(), AS_OF)
    assert assignment2 == assignment
    assert [(u.name, u.phone, u.city, u.created_at) for u in users2] == \
           [(u.name, u.phone, u.city, u.created_at) for u in users]
    assert seed.build_messages(listings, users, AS_OF) == seed.build_messages(listings, users2, AS_OF)


def test_listing_rows_carry_no_labels(built):
    active, _, _, listings = built
    assert {"is_price_outlier", "dedup_group_id"} <= set(active.columns)  # present in the file...
    assert not seed.FORBIDDEN_LISTING_COLS & set(listings[0])           # ...but never loaded
    assert not seed.FORBIDDEN_LISTING_COLS & set(seed.LISTING_COLS)
    assert "is_price_outlier" in seed.MARKET_COLS and "dedup_group_id" not in seed.MARKET_COLS


def test_titles():
    assert seed.make_title({"year": 2016, "make": "Toyota", "model": "Corolla", "variant": "GLi 1.3"}) \
        == "2016 Toyota Corolla GLi 1.3"
    assert seed.make_title({"year": 2021, "make": "Toyota", "model": "Yaris Hatchback", "variant": None}) \
        == "2021 Toyota Yaris Hatchback"


def test_messages_and_reports(built):
    _, users, _, listings = built
    msgs = seed.build_messages(listings, users, AS_OF)
    reports = seed.build_reports(listings, users, AS_OF)
    assert len({m["listing_id"] for m in msgs}) == seed.N_THREADS
    assert not any(re.search(r"\d{4}-?\d{7}", m["body"]) for m in msgs), "no phone numbers"
    by_id = {u.id: u for u in users}
    listing_seller = {l["id"]: l["seller_id"] for l in listings}
    flagged = [r for r in reports if r["status"] != "dismissed"]
    assert flagged and all(by_id[listing_seller[r["listing_id"]]].bad_history for r in flagged)
    assert all(r["created_at"] <= AS_OF for r in reports)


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
