"""Mandi AI - hybrid search over knowledge_chunks (pgvector + full-text, reciprocal rank fusion).

Usage
    python rag/search_knowledge.py "seller wants token money before viewing"
    python rag/search_knowledge.py "parts availability" --make Honda --model Civic -k 5
    python rag/search_knowledge.py "cheap car" --source-type scam_guide --sp-id SP-1

Two ranked lists are fused with reciprocal rank fusion (score = sum of 1 / (60 + rank)):
- Vector: cosine distance between the query embedding and chunk embeddings (HNSW index).
  The query is embedded with the same model and the "task: search result | query: ..." format
  as data/embed.py. Query vectors go into the shared local cache, so repeated queries cost no
  quota. If no embedding is available (no key, quota used up), search falls back to text only.
- Text: the `simple` search_tsv column (D23). The query becomes an OR of its words, minus
  common English stopwords, each with prefix matching and a trailing plural "s" removed, so
  "problems" matches "problem". Ranked with ts_rank_cd, normalised by log(length) (flag 1) so
  long chunks that repeat one common word don't crowd out short, focused ones.

Filters (all optional): make, model, source_type ('car_note' | 'scam_guide'), sp_id, chunk_kind.
This module is the retrieval core; the knowledge MCP server will call search().
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from data import embed  # noqa: E402
from db import config, migrate  # noqa: E402

RRF_K = 60
CANDIDATES = 30
STOPWORDS = set("""a an and are as at be but by can do does for from has have how i if in into is it
its me my not of on or so still than that the their them then there these they this to too
was were what when where which who why will with you your""".split())


@dataclass
class Hit:
    id: str
    doc_id: str
    source_type: str
    section: str
    make: str | None
    model: str | None
    sp_id: str | None
    chunk_kind: str
    content: str
    sources: list[dict]
    score: float
    vector_rank: int | None
    text_rank: int | None

    @property
    def first_line(self) -> str:
        """First line of the body, after the "<prefix>:" line."""
        lines = self.content.split("\n", 1)
        return (lines[1] if len(lines) > 1 else lines[0]).split("\n", 1)[0]


def text_query(query: str) -> str | None:
    """OR-of-prefixes tsquery text for the `simple` configuration, or None if nothing is left."""
    terms = []
    for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", query.lower()):
        if w in STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        terms.append(f"{w}:*")
    return " | ".join(dict.fromkeys(terms)) or None


def _filters(make, model, source_type, sp_id, chunk_kind) -> tuple[str, list]:
    clauses, params = [], []
    for col, val in (("make", make), ("model", model)):
        if val:
            clauses.append(f"lower({col}) = lower(%s)")
            params.append(val)
    for col, val in (("source_type", source_type), ("sp_id", sp_id), ("chunk_kind", chunk_kind)):
        if val:
            clauses.append(f"{col} = %s")
            params.append(val)
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


def query_vector(query: str, *, model: str, dim: int, cache: embed.EmbeddingCache | None,
                 embedder=None) -> list[float] | None:
    text = embed.query_input(query, model)
    h = embed.embedding_hash(text, model, dim)
    if cache is not None and h in cache:
        return cache.get(h)
    try:
        embedder = embedder or embed.Embedder(model, dim, rpm=0)
        vec = embedder.embed([text], task="RETRIEVAL_QUERY")[0]
    except (embed.QuotaExhausted, SystemExit) as e:
        print(f"note: no query embedding ({e}); using full-text search only", file=sys.stderr)
        return None
    if cache is not None:
        cache.add({h: vec})
        cache.save()
    return vec


def search(conn, query: str, k: int = 5, *, make: str | None = None, model: str | None = None,
           source_type: str | None = None, sp_id: str | None = None,
           chunk_kind: str | None = None, vector: list[float] | None = None,
           use_vector: bool = True, cache: embed.EmbeddingCache | None = None,
           embedder=None, candidates: int = CANDIDATES) -> list[Hit]:
    """Top-k chunks for the query. Pass `vector` to skip embedding the query."""
    where, params = _filters(make, model, source_type, sp_id, chunk_kind)
    ranks: dict[str, dict[str, int]] = {}

    if use_vector and vector is None:
        emb_model, dim = config.embed_model(), config.embed_dim()
        vector = query_vector(query, model=emb_model, dim=dim, cache=cache, embedder=embedder)
    if vector is not None:
        rows = conn.execute(
            f"SELECT id FROM knowledge_chunks WHERE embedding IS NOT NULL{where} "
            "ORDER BY embedding <=> %s::vector LIMIT %s",
            [*params, embed.vector_literal(vector), candidates]).fetchall()
        for rank, (cid,) in enumerate(rows, 1):
            ranks.setdefault(cid, {})["vector"] = rank

    tsq = text_query(query)
    if tsq:
        rows = conn.execute(
            f"SELECT id FROM knowledge_chunks, to_tsquery('simple', %s) q "
            f"WHERE search_tsv @@ q{where} ORDER BY ts_rank_cd(search_tsv, q, 1) DESC, id LIMIT %s",
            [tsq, *params, candidates]).fetchall()
        for rank, (cid,) in enumerate(rows, 1):
            ranks.setdefault(cid, {})["text"] = rank

    scored = sorted(((sum(1.0 / (RRF_K + r) for r in rr.values()), cid) for cid, rr in ranks.items()),
                    key=lambda t: (-t[0], t[1]))[:k]
    if not scored:
        return []
    ids = [cid for _, cid in scored]
    cols = "id, doc_id, source_type, section, make, model, sp_id, chunk_kind, content, sources"
    by_id = {r[0]: r for r in conn.execute(
        f"SELECT {cols} FROM knowledge_chunks WHERE id = ANY(%s)", (ids,)).fetchall()}
    hits = []
    for score, cid in scored:
        r = by_id[cid]
        sources = r[9] if isinstance(r[9], list) else json.loads(r[9])
        hits.append(Hit(*r[:9], sources=sources, score=score,
                        vector_rank=ranks[cid].get("vector"), text_rank=ranks[cid].get("text")))
    return hits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query", nargs="+")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--make")
    ap.add_argument("--model")
    ap.add_argument("--source-type", choices=["car_note", "scam_guide"])
    ap.add_argument("--sp-id")
    ap.add_argument("--chunk-kind", choices=["body", "lookalike"])
    ap.add_argument("--text-only", action="store_true", help="skip the vector search")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    config.load_env()
    cache = embed.EmbeddingCache(embed.CACHE_PATH)
    with migrate.connect() as conn:
        for q in args.query:
            print(f'\n"{q}"')
            hits = search(conn, q, args.k, make=args.make, model=args.model,
                          source_type=args.source_type, sp_id=args.sp_id,
                          chunk_kind=args.chunk_kind, use_vector=not args.text_only, cache=cache)
            for i, h in enumerate(hits, 1):
                where = h.sp_id or f"{h.make} {h.model}"
                print(f"  {i}. [{h.id}] {where} | {h.section} ({h.chunk_kind}; "
                      f"vector #{h.vector_rank}, text #{h.text_rank})")
                print(f"     {h.first_line[:160]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
