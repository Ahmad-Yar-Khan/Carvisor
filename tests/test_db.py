"""Database tests: run after `make db-reset seed` (or `python data/seed.py --reset`).

Skipped when Postgres is not reachable at DATABASE_URL. Count checks are skipped after a
`--limit` seed.

Run: python -m pytest tests/test_db.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
psycopg = pytest.importorskip("psycopg")
from db import config, migrate  # noqa: E402

PROCESSED = ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def conn():
    try:
        c = psycopg.connect(config.database_url(), connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable at DATABASE_URL (docker compose up -d)")
    exists = c.execute("SELECT to_regclass('public.listings')").fetchone()[0]
    if exists is None or c.execute("SELECT count(*) FROM listings").fetchone()[0] == 0:
        c.close()
        pytest.skip("database not seeded (python data/seed.py)")
    yield c
    c.close()


def one(conn, sql, params=None):
    return conn.execute(sql, params).fetchone()[0]


@pytest.fixture(scope="module")
def full_seed(conn):
    n_active = len(pd.read_parquet(PROCESSED / "active_listings.parquet", columns=["listing_id"]))
    if one(conn, "SELECT count(*) FROM listings WHERE id LIKE 'ML-%'") < n_active:
        pytest.skip("seeded with --limit; count checks need a full seed")
    return n_active


def columns(conn, table: str) -> set[str]:
    return {r[0] for r in conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' "
        "AND table_name = %s", (table,))}


def test_row_counts(conn, full_seed):
    n_market = len(pd.read_parquet(PROCESSED / "market_data.parquet", columns=["listing_id"]))
    assert one(conn, "SELECT count(*) FROM listings") == full_seed
    assert one(conn, "SELECT count(*) FROM market_comparables") == n_market
    assert one(conn, "SELECT count(*) FROM users") == 3


def test_copilot_tables_only(conn):
    tables = {r[0] for r in conn.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")}
    assert tables == {"users", "listings", "market_comparables", "knowledge_chunks", "saved_reports",
                      "audit_log", "pending_approvals", "schema_migrations"}


def test_listings_are_read_only_snapshot_rows(conn):
    cols = columns(conn, "listings")
    assert not cols & {"seller_id", "status", "created_at", "updated_at"}
    assert {"listed_at", "description", "description_source", "embedding", "embedding_hash",
            "search_tsv", "make", "model", "variant", "year", "price_pkr", "city"} <= cols
    assert one(conn, "SELECT count(*) FROM listings WHERE listed_at IS NULL") == 0


def test_demo_users_use_allowlisted_emails(conn):
    assert columns(conn, "users") == {"id", "name", "email", "city", "created_at", "preferences"}
    emails = [r[0] for r in conn.execute("SELECT email FROM users ORDER BY id")]
    allow = set(config.demo_emails())
    assert emails and all(e in allow for e in emails)


def test_saved_reports_schema(conn):
    assert columns(conn, "saved_reports") == {"id", "user_id", "kind", "input", "output", "created_at"}
    with pytest.raises(psycopg.errors.CheckViolation):
        with conn.transaction():
            conn.execute("INSERT INTO saved_reports (user_id, kind) VALUES (1, 'listing')")


def test_knowledge_chunks_schema(conn):
    assert {"id", "doc_id", "source_type", "make", "model", "section", "content", "source", "license",
            "embedding", "search_tsv"} <= columns(conn, "knowledge_chunks")
    indexes = {r[0] for r in conn.execute(
        "SELECT indexdef FROM pg_indexes WHERE tablename = 'knowledge_chunks'")}
    assert any("hnsw" in i and "embedding" in i for i in indexes)
    assert any("gin" in i and "search_tsv" in i for i in indexes)
    dim = one(conn, """SELECT atttypmod FROM pg_attribute
                       WHERE attrelid = 'knowledge_chunks'::regclass AND attname = 'embedding'""")
    assert dim == config.embed_dim()


def test_audit_log_risk_tiers(conn):
    for tier in ("read", "write", "external"):
        with conn.transaction(force_rollback=True):
            conn.execute("INSERT INTO audit_log (agent, tool, risk_tier, decision) "
                         "VALUES ('buyer', 'market.search_listings', %s, 'allow')", (tier,))
    with pytest.raises(psycopg.errors.CheckViolation):
        with conn.transaction():
            conn.execute("INSERT INTO audit_log (agent, tool, risk_tier, decision) "
                         "VALUES ('buyer', 'x', 'destructive', 'allow')")


def test_pending_approvals_has_action_columns(conn):
    assert {"action_type", "target", "payload"} <= columns(conn, "pending_approvals")
    with pytest.raises(psycopg.errors.CheckViolation):
        with conn.transaction():
            conn.execute("INSERT INTO pending_approvals (agent, tool, action_type, target) "
                         "VALUES ('buyer', 'gmail.send', 'delete_listing', 'x@example.com')")


def test_filtered_query_automatic_corolla_lahore_under_4m(conn, full_seed):
    rows = conn.execute("""
        SELECT id, title, price_pkr FROM listings
        WHERE make = 'Toyota' AND model = 'Corolla'
          AND transmission = 'automatic' AND city = 'Lahore' AND price_pkr < 4000000
        ORDER BY price_pkr""").fetchall()
    assert rows
    assert all(r[2] < 4_000_000 and "Corolla" in r[1] for r in rows)


def test_full_text_search(conn):
    assert one(conn, "SELECT count(*) FROM listings WHERE search_tsv @@ plainto_tsquery('simple', 'corolla')") > 0


def test_no_holdout_ids_in_db(conn):
    holdout = list(pd.read_parquet(PROCESSED / "eval_holdout.parquet", columns=["listing_id"])["listing_id"])
    assert 480 <= len(holdout) <= 500
    for table in ("listings", "market_comparables"):
        assert one(conn, f"SELECT count(*) FROM {table} WHERE id = ANY(%s)", (holdout,)) == 0, table


def test_listings_have_no_label_columns(conn):
    cols = columns(conn, "listings")
    assert not cols & {"is_price_outlier", "dedup_group_id", "is_scam", "scam_label"}
    assert "is_mileage_suspect" in cols


def test_embedding_column_matches_config(conn):
    assert migrate.embedding_column_dim(conn) == config.embed_dim()
    indexes = {r[0] for r in conn.execute("SELECT indexdef FROM pg_indexes WHERE tablename = 'listings'")}
    assert any("hnsw" in i and "embedding" in i for i in indexes)
    assert any("gin" in i and "search_tsv" in i for i in indexes)


def test_embedded_rows_are_well_formed(conn):
    n = one(conn, "SELECT count(*) FROM listings WHERE embedding IS NOT NULL")
    if n == 0:
        pytest.skip("no embeddings yet (python data/embed.py)")
    bad = one(conn, """SELECT count(*) FROM listings WHERE embedding IS NOT NULL
                       AND (embedding_model IS NULL OR embedding_hash IS NULL
                            OR abs(vector_norm(embedding) - 1) > 0.01)""")
    assert bad == 0


def test_embed_commits_each_batch(conn):
    """Regression: writes must be visible to other connections right away, not only when
    the script exits (conn.transaction() inside an open transaction is just a savepoint)."""
    sys.path.insert(0, str(ROOT / "data"))
    import embed
    row = conn.execute("SELECT id, embedding_hash, embedding::text, embedding_model FROM listings "
                       "WHERE embedding IS NOT NULL LIMIT 1").fetchone()
    if row is None:
        pytest.skip("no embeddings yet (python data/embed.py)")
    lid, h, vec, model = row
    conn.commit()
    with psycopg.connect(config.database_url()) as writer, psycopg.connect(config.database_url()) as reader:
        writer.execute("SELECT 1")  # open a transaction first, like embed.main does
        before = one(reader, "SELECT embedded_at FROM listings WHERE id = %s", (lid,))
        reader.commit()
        embed.write_vectors(writer, [(lid, h, __import__("json").loads(vec))], model)  # same vector back
        after = one(reader, "SELECT embedded_at FROM listings WHERE id = %s", (lid,))
        assert after > before
