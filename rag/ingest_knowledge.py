"""Mandi AI - chunk, embed and load the knowledge base into knowledge_chunks.

Usage
    python rag/ingest_knowledge.py              # upsert chunks, embed new or changed ones
    python rag/ingest_knowledge.py --dry-run    # parse and chunk only: counts and a sample
    python rag/ingest_knowledge.py --limit 20   # embed at most 20 chunks via the API
    python rag/ingest_knowledge.py --no-embed   # upsert chunks without embedding

Sources: knowledge/cars/*.md (car notes) and knowledge/scam_patterns.md (scam guide).

Chunking (decisions D39 and D44)
- Car notes: one chunk per "##" section; Sources is not embedded (its entries are stored as
  metadata on the chunks that cite them). A section over ~400 tokens is split at bullet
  boundaries into ~300-400-token chunks. Every chunk starts "<Make Model> — <Section>:".
- Market snapshot: only the generated summary bullets, never the tables. Agents get exact
  figures from the market MCP server.
- Other tables (e.g. a variant price table) are rewritten as one bullet per row
  ("Variant: 2.7 G; Price: Rs 14,929,000"), so no markdown table is embedded.
- Scam guide: per SP section, the template parts (Description, Red-flag signals, ...) are packed
  into chunks of up to ~400 tokens, prefixed "SP-<n> <title> — <parts>:". The "Legitimate
  look-alikes" part is always its own chunk with chunk_kind = 'lookalike'.

Each chunk stores only the sources it cites ([S#] tags), plus make, model, section, sp_id,
source_type and review_status. Embeddings reuse data/embed.py: same model, dimension, input
format, hash scheme and local cache as the listings. A chunk is re-embedded only when its
embedding hash (model, dimension, text) changes; if the daily quota runs out, progress is kept
and the next run continues. search_tsv is a generated column, filled by Postgres.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from data import embed  # noqa: E402
from db import config, migrate  # noqa: E402

KNOWLEDGE = PROJECT_ROOT / "knowledge"
SCAM_GUIDE = KNOWLEDGE / "scam_patterns.md"
KB_LICENSE = "CC BY-SA 4.0"
MAX_TOKENS = 400
SKIP_SECTIONS = {"Sources"}
MARKET_SECTION = "Market snapshot (2025)"
SCAM_PARTS = ["Description", "Red-flag signals", "Example ad phrases", "Legitimate look-alikes",
              "How a buyer can verify", "Severity"]
LOOKALIKE_PART = "Legitimate look-alikes"
SOURCE_FIELDS = ("id", "url", "title", "publisher", "published", "accessed", "license", "scope")


def n_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English text)."""
    return math.ceil(len(text) / 4)


@dataclass
class Chunk:
    id: str
    doc_id: str
    source_type: str          # 'car_note' | 'scam_guide'
    section: str
    prefix: str               # "<Make Model> — <Section>:" or "SP-<n> <title> — <part>:"
    body: str
    title: str                # short document title, used in the embedding input
    source: str               # file the chunk came from
    review_status: str
    sources: list[dict] = field(default_factory=list)
    make: str | None = None
    model: str | None = None
    sp_id: str | None = None
    chunk_kind: str = "body"
    chunk_index: int = 1

    @property
    def content(self) -> str:
        return f"{self.prefix}\n{self.body}"

    def embed_text(self, model: str) -> str:
        if embed._uses_task_type(model):
            return f"{self.title}\n{self.content}"
        return f"title: {self.title} | text: {self.content}"

    def content_hash(self) -> str:
        meta = [self.content, self.doc_id, self.source_type, self.section, self.make, self.model,
                self.sp_id, self.chunk_kind, self.chunk_index, self.review_status, self.sources]
        return hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- parsing
def split_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        raise ValueError("no frontmatter")
    _, fm, body = text.split("---", 2)
    return yaml.safe_load(fm) or {}, body


def sections(body: str) -> list[tuple[str, str]]:
    """(heading, text) for each "## " section, in order. Text before the first one is dropped."""
    parts = re.split(r"^## (.+)$", body, flags=re.M)
    return [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts), 2)]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def table_to_bullets(lines: list[str]) -> list[str]:
    """A markdown table as one bullet per row: "- Header: value; Header: value"."""
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    header, data = rows[0], [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c) for c in r)]
    return ["- " + "; ".join(f"{h}: {v}" for h, v in zip(header, r) if v) for r in data]


def units(text: str) -> list[str]:
    """Split section text into units that are never cut: a top-level bullet with its nested
    lines, a paragraph, or a table row. A lead-in line ending in ':' stays with what follows."""
    out: list[str] = []
    cur: list[str] = []
    table: list[str] = []
    glue = False   # previous unit was a lead-in ("...:") and must join the next one

    def flush():
        nonlocal cur, glue
        if cur:
            block = "\n".join(cur).strip()
            if glue and out:
                out[-1] = f"{out[-1]}\n{block}"
            else:
                out.append(block)
            glue = block.rstrip("*").rstrip().endswith(":")
            cur = []

    def flush_table():
        # A table becomes one unit (one bullet per row), joined to its lead-in line if any.
        nonlocal table, glue
        if table:
            rows = "\n".join(table_to_bullets(table))
            if glue and out:
                out[-1] = f"{out[-1]}\n{rows}"
            else:
                out.append(rows)
            glue = False
            table = []

    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            flush()
            table.append(line)
            continue
        flush_table()
        if not line.strip():
            flush()
        elif line.startswith("- "):          # new top-level bullet
            flush()
            cur = [line]
        else:                                # nested bullet, wrapped line or paragraph text
            cur.append(line)
    flush()
    flush_table()
    return [u for u in out if u]


def pack(parts: list[str], max_tokens: int = MAX_TOKENS) -> list[list[str]]:
    """Group units into chunks of at most ~max_tokens, balanced in size, never splitting a unit.
    A single unit larger than max_tokens becomes a chunk of its own."""
    total = sum(n_tokens(p) for p in parts)
    if total <= max_tokens:
        return [parts]
    target = total / math.ceil(total / max_tokens)
    groups: list[list[str]] = [[]]
    size = 0
    for p in parts:
        t = n_tokens(p)
        if groups[-1] and (size + t > max_tokens or size + t / 2 > target):
            groups.append([])
            size = 0
        groups[-1].append(p)
        size += t
    return groups


def cited_sources(text: str, by_id: dict[str, dict]) -> list[dict]:
    ids = sorted(set(re.findall(r"\[(S\d+)\]", text)), key=lambda s: int(s[1:]))
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"cites unknown sources {missing}")
    def value(v):   # YAML dates load as datetime.date; store ISO strings
        return v.isoformat() if hasattr(v, "isoformat") else v
    return [{k: value(by_id[i].get(k)) for k in SOURCE_FIELDS if k in by_id[i] or k != "scope"}
            for i in ids]


def market_bullets(text: str) -> str:
    """Only the summary bullets of the generated market-facts block (no tables)."""
    block = text.split("<!-- market-facts:begin", 1)[1].split("<!-- market-facts:end", 1)[0]
    return "\n".join(ln for ln in block.splitlines() if ln.startswith("- "))


def car_note_chunks(path: Path) -> list[Chunk]:
    fm, body = split_frontmatter(path.read_text(encoding="utf-8"))
    name = f"{fm['make']} {fm['model']}"
    doc_id = f"car/{path.stem}"
    by_id = {s["id"]: s for s in fm.get("sources") or []}
    chunks = []
    for heading, text in sections(body):
        if heading in SKIP_SECTIONS:
            continue
        parts = [market_bullets(text)] if heading == MARKET_SECTION else units(text)
        prefix = f"{name} — {heading}:"
        for i, group in enumerate(pack(parts, MAX_TOKENS - n_tokens(prefix)), 1):
            body_text = "\n".join(group)
            chunks.append(Chunk(
                id=f"{doc_id}#{slug(heading)}-{i}", doc_id=doc_id, source_type="car_note",
                section=heading, prefix=prefix, body=body_text, title=name,
                source=path.relative_to(PROJECT_ROOT).as_posix(),
                review_status=fm.get("review_status", "draft"),
                sources=cited_sources(body_text, by_id), make=fm["make"], model=fm["model"],
                chunk_index=i))
    return chunks


def scam_parts(text: str) -> list[tuple[str, str]]:
    """(part name, text) for the template parts of one SP section, in order."""
    labels = "|".join(re.escape(p) for p in SCAM_PARTS)
    pieces = re.split(rf"^(?=\*\*(?:{labels})[.:]\*\*)", text.strip(), flags=re.M)
    out = []
    for piece in pieces:
        m = re.match(rf"\*\*({labels})[.:]\*\*", piece)
        if m:
            out.append((m.group(1), piece.strip()))
    return out


def scam_chunks(path: Path = SCAM_GUIDE) -> list[Chunk]:
    fm, body = split_frontmatter(path.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in fm.get("sources") or []}
    chunks = []
    for heading, text in sections(body):
        m = re.match(r"SP-(\d+)\. (.+)", heading)
        if not m:
            continue   # "Sources"
        sp_id, title = f"SP-{m.group(1)}", m.group(2)
        label = f"{sp_id} {title}"

        def make(part_names, body_text, kind, idx, suffix):
            return Chunk(
                id=f"scam/{sp_id}#{suffix}", doc_id="scam/patterns", source_type="scam_guide",
                section=heading, prefix=f"{label} — {', '.join(part_names)}:", body=body_text,
                title=label, source=path.relative_to(PROJECT_ROOT).as_posix(),
                review_status=fm.get("review_status", "draft"),
                sources=cited_sources(body_text, by_id), sp_id=sp_id, chunk_kind=kind,
                chunk_index=idx)

        parts = scam_parts(text)
        body_parts = [(n, t) for n, t in parts if n != LOOKALIKE_PART]
        # Units carry their part name so a split part keeps its label in the prefix.
        tagged = [(n, u) for n, t in body_parts for u in units(t)]
        idx = 0
        budget = MAX_TOKENS - n_tokens(f"{label} — {', '.join(SCAM_PARTS[:3])}:")
        for group_texts in pack([u for _, u in tagged], budget):
            names = list(dict.fromkeys(n for n, u in tagged if u in group_texts))
            idx += 1
            chunks.append(make(names, "\n".join(group_texts), "body", idx, str(idx)))
        for n, t in parts:
            if n == LOOKALIKE_PART:
                idx += 1
                chunks.append(make([n], t, "lookalike", idx, "lookalike"))
    return chunks


def all_chunks() -> list[Chunk]:
    chunks = [c for p in sorted((KNOWLEDGE / "cars").glob("*.md")) for c in car_note_chunks(p)]
    chunks += scam_chunks()
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids")
    return chunks


# --------------------------------------------------------------------------- database
UPSERT_SQL = """
INSERT INTO knowledge_chunks (id, doc_id, source_type, make, model, section, content, source,
    license, sp_id, chunk_kind, chunk_index, review_status, sources, content_hash, ingested_at)
VALUES (%(id)s, %(doc_id)s, %(source_type)s, %(make)s, %(model)s, %(section)s, %(content)s,
    %(source)s, %(license)s, %(sp_id)s, %(chunk_kind)s, %(chunk_index)s, %(review_status)s,
    %(sources)s, %(content_hash)s, now())
ON CONFLICT (id) DO UPDATE SET
    doc_id = EXCLUDED.doc_id, source_type = EXCLUDED.source_type, make = EXCLUDED.make,
    model = EXCLUDED.model, section = EXCLUDED.section, content = EXCLUDED.content,
    source = EXCLUDED.source, license = EXCLUDED.license, sp_id = EXCLUDED.sp_id,
    chunk_kind = EXCLUDED.chunk_kind, chunk_index = EXCLUDED.chunk_index,
    review_status = EXCLUDED.review_status, sources = EXCLUDED.sources,
    content_hash = EXCLUDED.content_hash,
    ingested_at = CASE WHEN knowledge_chunks.content_hash IS DISTINCT FROM EXCLUDED.content_hash
                       THEN now() ELSE knowledge_chunks.ingested_at END,
    -- A stored vector stays only while it still matches the text to embed.
    embedding = CASE WHEN knowledge_chunks.embedding_hash = %(embedding_hash)s
                     THEN knowledge_chunks.embedding END,
    embedding_model = CASE WHEN knowledge_chunks.embedding_hash = %(embedding_hash)s
                           THEN knowledge_chunks.embedding_model END,
    embedded_at = CASE WHEN knowledge_chunks.embedding_hash = %(embedding_hash)s
                       THEN knowledge_chunks.embedded_at END,
    embedding_hash = CASE WHEN knowledge_chunks.embedding_hash = %(embedding_hash)s
                          THEN knowledge_chunks.embedding_hash END
"""


def upsert(conn, chunks: list[Chunk], model: str, dim: int) -> dict[str, int]:
    before = dict(conn.execute("SELECT id, content_hash FROM knowledge_chunks").fetchall())
    rows = [{"id": c.id, "doc_id": c.doc_id, "source_type": c.source_type, "make": c.make,
             "model": c.model, "section": c.section, "content": c.content, "source": c.source,
             "license": KB_LICENSE, "sp_id": c.sp_id, "chunk_kind": c.chunk_kind,
             "chunk_index": c.chunk_index, "review_status": c.review_status,
             "sources": json.dumps(c.sources), "content_hash": c.content_hash(),
             "embedding_hash": embed.embedding_hash(c.embed_text(model), model, dim)}
            for c in chunks]
    conn.cursor().executemany(UPSERT_SQL, rows)
    keep = [c.id for c in chunks]
    removed = conn.execute("DELETE FROM knowledge_chunks WHERE NOT (id = ANY(%s))", (keep,)).rowcount
    conn.commit()
    new = sum(1 for r in rows if r["id"] not in before)
    changed = sum(1 for r in rows if r["id"] in before and before[r["id"]] != r["content_hash"])
    return {"new": new, "changed": changed, "unchanged": len(rows) - new - changed,
            "removed": removed}


def pending(conn, chunks: list[Chunk], model: str, dim: int) -> list[tuple[str, str, str]]:
    """(id, text, hash) for chunks whose stored embedding is missing or stale."""
    stored = dict(conn.execute("SELECT id, embedding_hash FROM knowledge_chunks "
                               "WHERE embedding IS NOT NULL").fetchall())
    out = []
    for c in chunks:
        text = c.embed_text(model)
        h = embed.embedding_hash(text, model, dim)
        if stored.get(c.id) != h:
            out.append((c.id, text, h))
    return out


def write_vectors(conn, rows: list[tuple[str, str, list[float]]], model: str) -> None:
    conn.cursor().executemany(
        "UPDATE knowledge_chunks SET embedding = %s::vector, embedding_model = %s, "
        "embedding_hash = %s, embedded_at = now() WHERE id = %s",
        [(embed.vector_literal(v), model, h, cid) for cid, h, v in rows])
    conn.commit()


def backfill_cache(conn, cache: embed.EmbeddingCache) -> int:
    rows = conn.execute("SELECT embedding_hash, embedding::text FROM knowledge_chunks "
                        "WHERE embedding IS NOT NULL AND embedding_hash IS NOT NULL").fetchall()
    new = {h: json.loads(v) for h, v in rows if h not in cache}
    if new:
        cache.add(new)
        cache.save()
    return len(new)


def ingest(conn, chunks: list[Chunk], *, model: str, dim: int, cache: embed.EmbeddingCache,
           embedder_factory=None, limit: int | None = None, batch: int = embed.DEFAULT_BATCH,
           do_embed: bool = True, log=print) -> dict:
    """Upsert chunks, restore cached vectors, embed the rest. Returns counts.

    embedder_factory() is called only if something needs the API (tests pass one that fails)."""
    stats = upsert(conn, chunks, model, dim)
    stats.update(restored=0, embedded=0, pending=0, quota_exhausted=False)
    backfill_cache(conn, cache)
    todo = pending(conn, chunks, model, dim)
    cached = [t for t in todo if t[2] in cache]
    for start in range(0, len(cached), 500):
        write_vectors(conn, [(cid, h, cache.get(h)) for cid, _, h in cached[start:start + 500]], model)
    stats["restored"] = len(cached)
    api_todo = [t for t in todo if t[2] not in cache]
    if limit is not None:
        api_todo = api_todo[:limit]
    if do_embed and api_todo:
        embedder = embedder_factory()
        try:
            for start in range(0, len(api_todo), batch):
                part = api_todo[start:start + batch]
                vectors = embedder.embed([t for _, t, _ in part])
                write_vectors(conn, [(cid, h, v) for (cid, _, h), v in zip(part, vectors)], model)
                cache.add({h: v for (_, _, h), v in zip(part, vectors)})
                cache.save()
                stats["embedded"] += len(part)
                log(f"  embedded {stats['embedded']:,} / {len(api_todo):,}")
        except embed.QuotaExhausted as e:
            stats["quota_exhausted"] = True
            log(f"Stopped: {e}. Progress is saved; run again later to continue.")
    stats["pending"] = len(pending(conn, chunks, model, dim))
    return stats


# --------------------------------------------------------------------------- main
def summary(chunks: list[Chunk]) -> str:
    by_doc: dict[str, int] = {}
    for c in chunks:
        by_doc[c.doc_id] = by_doc.get(c.doc_id, 0) + 1
    sizes = sorted(n_tokens(c.content) for c in chunks)
    return (f"{len(chunks)} chunks from {len(by_doc)} documents "
            f"({sum(1 for c in chunks if c.source_type == 'car_note')} car-note, "
            f"{sum(1 for c in chunks if c.source_type == 'scam_guide')} scam-guide, "
            f"{sum(1 for c in chunks if c.chunk_kind == 'lookalike')} look-alike); "
            f"tokens per chunk: median {sizes[len(sizes) // 2]}, max {sizes[-1]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="chunk only; no database or API")
    ap.add_argument("--limit", type=int, help="embed at most this many chunks via the API")
    ap.add_argument("--no-embed", action="store_true", help="upsert chunks without embedding")
    ap.add_argument("--no-cache", action="store_true", help="don't read or write the local cache")
    ap.add_argument("--rpm", type=int, help=f"requests per minute (default {embed.DEFAULT_RPM})")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # the chunk prefix uses an em dash
    config.load_env()
    model, dim = config.embed_model(), config.embed_dim()
    chunks = all_chunks()
    print(summary(chunks))
    if args.dry_run:
        sample = next(c for c in chunks if c.section == "Strengths")
        print("\n--- sample chunk ---\n" + sample.content)
        return 0

    rpm = args.rpm if args.rpm is not None else int(os.environ.get("MANDI_EMBED_RPM") or embed.DEFAULT_RPM)
    batch = int(os.environ.get("MANDI_EMBED_BATCH") or embed.DEFAULT_BATCH)
    cache = embed.EmbeddingCache(None if args.no_cache else embed.CACHE_PATH)
    with migrate.connect() as conn:
        stats = ingest(conn, chunks, model=model, dim=dim, cache=cache,
                       embedder_factory=lambda: embed.Embedder(model, dim, rpm),
                       limit=args.limit, batch=batch, do_embed=not args.no_embed)
        total, embedded = conn.execute(
            "SELECT count(*), count(embedding) FROM knowledge_chunks").fetchone()
    print(f"chunks: {stats['new']} new, {stats['changed']} changed, {stats['unchanged']} unchanged, "
          f"{stats['removed']} removed; embeddings: {stats['restored']} restored from cache, "
          f"{stats['embedded']} via API; {embedded} / {total} chunks embedded")
    return 2 if stats["quota_exhausted"] else 0


if __name__ == "__main__":
    sys.exit(main())
