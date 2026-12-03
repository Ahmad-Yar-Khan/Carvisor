"""Knowledge-base ingestion and search (rag/ingest_knowledge.py, rag/search_knowledge.py).

Chunking tests run offline. Database tests use a throwaway schema and a fake embedder, so they
need Postgres but no API key or quota; they are skipped when Postgres is not reachable.

Run: python -m pytest tests/test_knowledge_ingest.py
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data import embed  # noqa: E402
from db import config  # noqa: E402
from rag import ingest_knowledge as ik  # noqa: E402
from rag import search_knowledge as sk  # noqa: E402

CAR_SECTIONS = ["Overview", "Variants and specs", "Market snapshot (2025)", "Strengths",
                "Weaknesses and common issues", "Ownership", "Who it suits"]


@pytest.fixture(scope="module")
def chunks():
    return ik.all_chunks()


# --------------------------------------------------------------------------- offline
def test_chunk_counts_per_document(chunks):
    notes = sorted((ROOT / "knowledge" / "cars").glob("*.md"))
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    assert set(by_doc) == {f"car/{p.stem}" for p in notes} | {"scam/patterns"}
    for p in notes:
        doc = by_doc[f"car/{p.stem}"]
        # Every section except Sources is present, in order, and none is empty.
        assert list(dict.fromkeys(c.section for c in doc)) == CAR_SECTIONS, p.name
        assert 7 <= len(doc) <= 14, (p.name, len(doc))
        assert sum(c.section == "Market snapshot (2025)" for c in doc) == 1
    scam = by_doc["scam/patterns"]
    sp_ids = list(dict.fromkeys(c.sp_id for c in scam))
    assert sp_ids == [f"SP-{i}" for i in range(1, 13)]
    for sp in sp_ids:
        kinds = [c.chunk_kind for c in scam if c.sp_id == sp]
        assert kinds.count("lookalike") == 1 and kinds.count("body") >= 1, sp
        assert kinds[-1] == "lookalike"


def test_metadata_present(chunks):
    for c in chunks:
        assert c.doc_id and c.section and c.source and c.review_status in {"draft", "reviewed"}
        assert c.source_type in {"car_note", "scam_guide"}
        if c.source_type == "car_note":
            assert c.make and c.model and c.sp_id is None and c.chunk_kind == "body", c.id
        else:
            assert re.fullmatch(r"SP-\d+", c.sp_id) and c.make is None, c.id
        assert len(c.content_hash()) == 16


def test_chunks_store_exactly_the_sources_they_cite(chunks):
    for c in chunks:
        cited = set(re.findall(r"\[(S\d+)\]", c.content))
        assert {s["id"] for s in c.sources} == cited, c.id
        for s in c.sources:
            assert {"url", "title", "publisher", "published", "accessed", "license"} <= set(s), c.id
            assert "pakwheels" not in s["url"].lower()
            assert s["published"] is None or re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", s["published"])
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", s["accessed"])
    # Undated pages (Wikipedia, official product pages) keep published = null; news has a date.
    corolla = [s for c in chunks if c.doc_id == "car/toyota-corolla" for s in c.sources]
    assert any(s["publisher"] == "Wikipedia" and s["published"] is None for s in corolla)
    assert any(s["published"] == "2026-10-14" for s in corolla)
    us = [s for c in chunks if c.sp_id for s in c.sources if "ftc.gov" in s["url"]]
    assert us and all(s["scope"] == "general (US guidance)" for s in us)


def test_every_chunk_has_its_prefix(chunks):
    for c in chunks:
        first = c.content.split("\n", 1)[0]
        if c.source_type == "car_note":
            assert first == f"{c.make} {c.model} — {c.section}:", c.id
        else:
            title = c.section.split(". ", 1)[1]
            parts = "|".join(re.escape(p) for p in ik.SCAM_PARTS)
            assert re.fullmatch(rf"{c.sp_id} {re.escape(title)} — ({parts})(, ({parts}))*:", first), c.id
            if c.chunk_kind == "lookalike":
                assert first.endswith("— Legitimate look-alikes:")
                assert "**Legitimate look-alikes.**" in c.content
            else:
                assert "Legitimate look-alikes" not in c.content
        assert c.content.split("\n", 1)[1].strip(), f"{c.id} has a prefix but no body"


def test_no_tables_embedded(chunks):
    for c in chunks:
        assert not re.search(r"^\s*\|", c.content, flags=re.M), c.id
        assert "Median price by model year" not in c.content
        assert "Typical mileage by age" not in c.content
        assert "market-facts" not in c.content
    for c in (c for c in chunks if c.section == "Market snapshot (2025)"):
        body = c.content.split("\n", 1)[1]
        assert all(ln.startswith("- **") for ln in body.splitlines()), c.id
        assert "**Listings:**" in body
    # Non-market tables survive as one bullet per row.
    fortuner = "\n".join(c.content for c in chunks if c.doc_id == "car/toyota-fortuner")
    assert "- Variant: GR-S; Price: Rs 20,469,000" in fortuner


def test_chunk_sizes(chunks):
    for c in chunks:
        assert ik.n_tokens(c.content) <= 420, (c.id, ik.n_tokens(c.content))


def test_pack_keeps_units_whole_and_balanced():
    units = [f"- bullet {i} " + "x" * 400 for i in range(9)]   # ~103 tokens each
    groups = ik.pack(units, 400)
    assert [u for g in groups for u in g] == units
    assert len(groups) == 3 and all(len(g) == 3 for g in groups)


def test_text_query():
    assert sk.text_query("is Mehran still made") == "mehran:* | made:*"
    assert sk.text_query("Vezel hybrid problems") == "vezel:* | hybrid:* | problem:*"
    assert sk.text_query("is it") is None


# --------------------------------------------------------------------------- database
psycopg = pytest.importorskip("psycopg")


class FakeEmbedder:
    """Deterministic unit vectors from the text hash; counts calls."""

    def __init__(self, dim: int):
        self.dim, self.calls, self.texts = dim, 0, 0

    def vector(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        values = [((seed[i % 32] + i * 7) % 251) / 125.0 - 1.0 for i in range(self.dim)]
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values]

    def embed(self, texts, task="RETRIEVAL_DOCUMENT"):
        self.calls += 1
        self.texts += len(texts)
        return [self.vector(t) for t in texts]


def _fail():
    raise AssertionError("the API should not be called on an unchanged re-run")


@pytest.fixture(scope="module")
def scratch():
    """A connection whose knowledge_chunks is an empty copy in a throwaway schema."""
    try:
        conn = psycopg.connect(config.database_url(), connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable at DATABASE_URL (docker compose up -d)")
    if conn.execute("SELECT to_regclass('public.knowledge_chunks')").fetchone()[0] is None:
        conn.close()
        pytest.skip("database not migrated (python db/migrate.py)")
    conn.execute("DROP SCHEMA IF EXISTS rag_test CASCADE")
    conn.execute("CREATE SCHEMA rag_test")
    conn.execute("CREATE TABLE rag_test.knowledge_chunks (LIKE public.knowledge_chunks INCLUDING ALL)")
    conn.execute("SET search_path TO rag_test, public")
    conn.commit()
    yield conn
    conn.rollback()
    conn.execute("DROP SCHEMA rag_test CASCADE")
    conn.commit()
    conn.close()


def test_ingest_then_rerun_embeds_nothing_new(scratch, chunks):
    model, dim = config.embed_model(), config.embed_dim()
    fake = FakeEmbedder(dim)
    first = ik.ingest(scratch, chunks, model=model, dim=dim, cache=embed.EmbeddingCache(None),
                      embedder_factory=lambda: fake, log=lambda *_: None)
    assert first["new"] == len(chunks) and first["embedded"] == len(chunks)
    assert first["pending"] == 0 and fake.texts == len(chunks)
    rows = scratch.execute("SELECT count(*), count(embedding), count(*) FILTER "
                           "(WHERE search_tsv IS NOT NULL AND search_tsv <> ''::tsvector) "
                           "FROM knowledge_chunks").fetchone()
    assert rows == (len(chunks), len(chunks), len(chunks))

    again = ik.ingest(scratch, chunks, model=model, dim=dim, cache=embed.EmbeddingCache(None),
                      embedder_factory=_fail, log=lambda *_: None)
    assert (again["new"], again["changed"], again["removed"], again["embedded"]) == (0, 0, 0, 0)
    assert again["unchanged"] == len(chunks) and again["pending"] == 0

    # Editing one chunk re-embeds only that chunk; dropping one removes its row.
    edited = [replace(c, body=c.body + "\n- Edited.") if i == 0 else c
              for i, c in enumerate(chunks[:-1])]
    third = ik.ingest(scratch, edited, model=model, dim=dim, cache=embed.EmbeddingCache(None),
                      embedder_factory=lambda: fake, log=lambda *_: None)
    assert (third["changed"], third["removed"], third["embedded"]) == (1, 1, 1)
    ik.ingest(scratch, chunks, model=model, dim=dim, cache=embed.EmbeddingCache(None),
              embedder_factory=lambda: fake, log=lambda *_: None)


def test_stored_metadata(scratch, chunks):
    rows = scratch.execute("SELECT id, make, model, sp_id, chunk_kind, review_status, sources, "
                           "license FROM knowledge_chunks").fetchall()
    assert len(rows) == len(chunks)
    by_id = {c.id: c for c in chunks}
    for cid, make, model, sp_id, kind, status, sources, lic in rows:
        c = by_id[cid]
        assert (make, model, sp_id, kind, status) == (c.make, c.model, c.sp_id, c.chunk_kind,
                                                       c.review_status)
        assert sources == c.sources and lic == "CC BY-SA 4.0"


def test_hybrid_search_and_filters(scratch, chunks):
    model, dim = config.embed_model(), config.embed_dim()
    fake = FakeEmbedder(dim)
    target = next(c for c in chunks if c.id == "scam/SP-2#1")
    vec = fake.vector(target.embed_text(model))
    hits = sk.search(scratch, "token money before viewing", 3, vector=vec)
    assert hits[0].id == target.id and hits[0].vector_rank == 1 and hits[0].text_rank is not None
    only = sk.search(scratch, "cheap car seller abroad", 10, sp_id="SP-4", use_vector=False)
    assert only and {h.sp_id for h in only} == {"SP-4"}
    looks = sk.search(scratch, "honest cheap listing accident repaired", 5, use_vector=False,
                      chunk_kind="lookalike")
    assert looks[0].id == "scam/SP-1#lookalike"
    civic = sk.search(scratch, "parts availability", 5, make="honda", model="civic",
                      use_vector=False)
    assert civic and {(h.make, h.model) for h in civic} == {("Honda", "Civic")}
    assert civic[0].section == "Ownership"
    assert sk.search(scratch, "is it", 5, use_vector=False) == []
