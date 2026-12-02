"""Mandi AI - embed listings for semantic search (pgvector).

Usage
    python data/embed.py                 # embed listings that are new or whose text changed
    python data/embed.py --limit 20      # only 20 listings (quick test)
    python data/embed.py --dry-run       # counts and a sample input, no API calls
    python data/embed.py --force         # re-embed everything

Each listing is embedded from its title, key attributes (city, registration, mileage,
transmission, fuel, engine, assembly, body, colour, features) and description. Price is left
out on purpose: prices change often and are filtered in SQL, so a price edit shouldn't need a
new embedding.

A row is skipped when its stored `embedding_hash` matches the hash of (model, dimension,
text), so re-runs only embed new or changed listings. Progress is committed per batch; if
the free-tier quota runs out, re-run later to continue.

Every vector is also kept in a local cache (data/processed/embeddings_cache.parquet,
git-ignored), keyed by the same hash. After `make db-reset seed`, this script restores
embeddings from the cache without any API calls; only listings whose text is new or changed
go to the API. The free tier allows 1,000 embedding requests per day and counts each text
as one request, so the cache matters. Embeddings already in the database are copied into
the cache on every run. Pass --no-cache to bypass it.

Config (environment, then .env):
    GEMINI_API_KEY       Google AI Studio key
    MANDI_EMBED_MODEL    default gemini-embedding-2
    MANDI_EMBED_DIM      default 768; must match the listings.embedding column
    MANDI_EMBED_BATCH    texts per request (default 50)
    MANDI_EMBED_RPM      max requests per minute (default 10)

Input format: gemini-embedding-2 has no task_type parameter, so the task goes in the text.
Documents use "title: {title} | text: {content}" and queries must use
"task: search result | query: {query}" (see query_input). gemini-embedding-001 uses the
RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY task types instead, and its truncated vectors are
normalised here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from db import config, migrate  # noqa: E402

CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "embeddings_cache.parquet"
DEFAULT_BATCH = 50
DEFAULT_RPM = 10
MAX_RETRIES = 5

FETCH_SQL = """
    SELECT id, title, description, city, registered_in, mileage_km, transmission, fuel,
           engine_cc, battery_kwh, assembly, body_type, color_raw, features, embedding_hash
    FROM listings ORDER BY id"""


# --------------------------------------------------------------------------- text
def _uses_task_type(model: str) -> bool:
    return model.startswith("gemini-embedding-001") or model.startswith("text-embedding")


def listing_content(row: dict) -> str:
    """Attributes and description as one block of text (no price, no labels)."""
    reg = row.get("registered_in")
    reg_text = "unregistered" if reg == "unregistered" else f"registered in {reg}" if reg else None
    facts = [f"for sale in {row['city']}" if row.get("city") else None, reg_text]
    if row.get("mileage_km") is not None:
        facts.append(f"{row['mileage_km']:,} km")
    facts += [row.get("transmission"), row.get("fuel")]
    if row.get("engine_cc"):
        facts.append(f"{row['engine_cc']} cc")
    if row.get("battery_kwh"):
        facts.append(f"{row['battery_kwh']:g} kWh battery")
    if row.get("assembly"):
        facts.append("imported" if row["assembly"] == "imported" else "locally assembled")
    facts += [row.get("body_type"), f"{row['color_raw']} colour" if row.get("color_raw") else None]
    lines = [", ".join(f for f in facts if f) + "."]
    if row.get("features"):
        lines.append("Features: " + ", ".join(row["features"]) + ".")
    if row.get("description"):
        lines.append(row["description"].strip())
    return "\n".join(lines)


def document_input(row: dict, model: str) -> str:
    content = listing_content(row)
    if _uses_task_type(model):
        return f"{row['title']}\n{content}"
    return f"title: {row['title']} | text: {content}"


def query_input(query: str, model: str | None = None) -> str:
    """Format a search query the same way the documents were embedded (for the buyer agent)."""
    model = model or config.embed_model()
    return query if _uses_task_type(model) else f"task: search result | query: {query}"


def embedding_hash(text: str, model: str, dim: int) -> str:
    return hashlib.sha256(f"{model}|{dim}|{text}".encode("utf-8")).hexdigest()[:16]


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"


def normalise(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


# --------------------------------------------------------------------------- API
class QuotaExhausted(RuntimeError):
    pass


class Embedder:
    def __init__(self, model: str, dim: int, rpm: int):
        from google import genai  # imported lazily so --dry-run and tests need no key
        key = os.environ.get("GEMINI_API_KEY", "")
        if not key or key == "your-gemini-api-key-here":
            raise SystemExit("GEMINI_API_KEY is not set (put it in .env), or use --skip-embeddings")
        self.client = genai.Client(api_key=key)
        self.model, self.dim = model, dim
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self._last = 0.0

    def _wait(self) -> None:
        delay = self._last + self.interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()

    def embed(self, texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        from google.genai import errors, types
        if _uses_task_type(self.model):
            contents = texts
            cfg = types.EmbedContentConfig(output_dimensionality=self.dim, task_type=task)
        else:
            # One Content per text: a plain list would be merged into a single embedding.
            contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
            cfg = types.EmbedContentConfig(output_dimensionality=self.dim)
        for attempt in range(MAX_RETRIES):
            self._wait()
            try:
                resp = self.client.models.embed_content(model=self.model, contents=contents, config=cfg)
                break
            except errors.APIError as e:
                retryable = e.code == 429 or (e.code or 0) >= 500
                if not retryable:
                    raise
                if e.code == 429 and "PerDay" in str(e):
                    # Daily quota: retrying within minutes can't help. The free tier counts
                    # every text as one request, even inside a batch.
                    reset = re.search(r"retry in ([0-9hms.]+?)\d*\.?\d*s", str(e))
                    raise QuotaExhausted("daily free-tier quota used up"
                                         + (f"; resets in {reset.group(1)}" if reset else "")) from None
                if attempt == MAX_RETRIES - 1:
                    if e.code == 429:
                        raise QuotaExhausted(str(e)[:200]) from None
                    raise
                wait = min(15 * 2 ** attempt, 240)
                print(f"  {e.code} from API, retrying in {wait}s", flush=True)
                time.sleep(wait)
        vectors = [list(e.values) for e in resp.embeddings]
        if len(vectors) != len(texts):
            raise RuntimeError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        if any(len(v) != self.dim for v in vectors):
            raise RuntimeError(f"API returned a dimension other than {self.dim}")
        return [normalise(v) for v in vectors]


# --------------------------------------------------------------------------- cache
class EmbeddingCache:
    """embedding_hash -> vector, stored as a parquet file. The hash already covers the
    model, dimension and text, so a hit is always safe to reuse."""

    def __init__(self, path: Path | None):
        self.path = path
        self.vectors: dict[str, list[float]] = {}
        if path is not None and path.exists():
            import pyarrow.parquet as pq
            table = pq.read_table(path)
            self.vectors = dict(zip(table.column("embedding_hash").to_pylist(),
                                    table.column("vector").to_pylist()))

    def __contains__(self, h: str) -> bool:
        return h in self.vectors

    def __len__(self) -> int:
        return len(self.vectors)

    def get(self, h: str) -> list[float]:
        return self.vectors[h]

    def add(self, items: dict[str, list[float]]) -> None:
        self.vectors.update(items)

    def save(self) -> None:
        if self.path is None:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq
        keys = sorted(self.vectors)
        table = pa.table({"embedding_hash": pa.array(keys, pa.string()),
                          "vector": pa.array([self.vectors[k] for k in keys], pa.list_(pa.float32()))})
        tmp = self.path.with_suffix(".tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, tmp)
        tmp.replace(self.path)  # atomic: a crash never leaves a half-written cache


def backfill_cache(conn, cache: EmbeddingCache) -> int:
    """Copy embeddings that are in the database but not yet in the cache."""
    rows = conn.execute("SELECT embedding_hash, embedding::text FROM listings "
                        "WHERE embedding IS NOT NULL AND embedding_hash IS NOT NULL").fetchall()
    new = {h: json.loads(v) for h, v in rows if h not in cache}
    if new:
        cache.add(new)
        cache.save()
    return len(new)


def write_vectors(conn, rows: list[tuple[str, str, list[float]]], model: str) -> None:
    """rows: (listing_id, embedding_hash, vector). Commits."""
    conn.cursor().executemany(
        "UPDATE listings SET embedding = %s::vector, embedding_model = %s, "
        "embedding_hash = %s, embedded_at = now() WHERE id = %s",
        [(vector_literal(v), model, h, lid) for lid, h, v in rows])
    # Commit every batch. (conn.transaction() would only be a savepoint here,
    # because the reads above already opened a transaction.)
    conn.commit()


# --------------------------------------------------------------------------- main
def pending_rows(conn, model: str, dim: int, force: bool) -> list[tuple[str, str, str]]:
    """(id, text, hash) for listings whose stored hash doesn't match their current text."""
    cur = conn.execute(FETCH_SQL)
    names = [d.name for d in cur.description]
    out = []
    for rec in cur.fetchall():
        row = dict(zip(names, rec))
        text = document_input(row, model)
        h = embedding_hash(text, model, dim)
        if force or row["embedding_hash"] != h:
            out.append((row["id"], text, h))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embed listings with Gemini into pgvector.")
    parser.add_argument("--limit", type=int, help="embed at most this many listings")
    parser.add_argument("--dry-run", action="store_true", help="show counts and a sample input only")
    parser.add_argument("--force", action="store_true", help="re-embed listings that are up to date")
    parser.add_argument("--batch-size", type=int, help=f"texts per request (default {DEFAULT_BATCH})")
    parser.add_argument("--rpm", type=int, help=f"requests per minute (default {DEFAULT_RPM})")
    parser.add_argument("--no-cache", action="store_true", help="don't read or write the local cache")
    args = parser.parse_args(argv)

    config.load_env()
    model, dim = config.embed_model(), config.embed_dim()
    batch = args.batch_size or int(os.environ.get("MANDI_EMBED_BATCH") or DEFAULT_BATCH)
    rpm = args.rpm if args.rpm is not None else int(os.environ.get("MANDI_EMBED_RPM") or DEFAULT_RPM)
    cache = EmbeddingCache(None if args.no_cache else CACHE_PATH)

    with migrate.connect() as conn:
        col_dim = migrate.embedding_column_dim(conn)
        if col_dim != dim:
            raise SystemExit(f"listings.embedding is vector({col_dim}) but MANDI_EMBED_DIM={dim}; "
                             "run `make db-reset seed` to rebuild with the new size")
        if not args.no_cache:
            added = backfill_cache(conn, cache)
            if added:
                print(f"cache: saved {added:,} embeddings from the database")
        todo = pending_rows(conn, model, dim, args.force)
        total = conn.execute("SELECT count(*) FROM listings").fetchone()[0]
        cached = [] if args.force else [t for t in todo if t[2] in cache]
        api_todo = [t for t in todo if args.force or t[2] not in cache]
        print(f"{model} ({dim} dims): {total - len(todo):,} of {total:,} listings up to date, "
              f"{len(cached):,} to restore from cache, {len(api_todo):,} to embed via API")
        if args.limit is not None:
            api_todo = api_todo[: args.limit]
        if args.dry_run:
            if api_todo:
                print("\n--- sample input ---\n" + api_todo[0][1])
            return 0

        for start in range(0, len(cached), 500):
            write_vectors(conn, [(lid, h, cache.get(h)) for lid, _, h in cached[start:start + 500]], model)
        if cached:
            print(f"restored {len(cached):,} embeddings from the cache (no API calls)")
        if not api_todo:
            return 0

        embedder = Embedder(model, dim, rpm)
        done = 0
        try:
            for start in range(0, len(api_todo), batch):
                chunk = api_todo[start:start + batch]
                vectors = embedder.embed([t for _, t, _ in chunk])
                write_vectors(conn, [(lid, h, v) for (lid, _, h), v in zip(chunk, vectors)], model)
                cache.add({h: v for (_, _, h), v in zip(chunk, vectors)})
                cache.save()
                done += len(chunk)
                print(f"  embedded {done:,} / {len(api_todo):,}", flush=True)
        except QuotaExhausted as e:
            print(f"\nStopped after {done:,} listings: {e}. "
                  "Progress is saved; run the same command later to continue.", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print(f"\nInterrupted after {done:,} listings; progress is saved.", file=sys.stderr)
            return 130
    print(f"done: {done:,} listings embedded via API")
    return 0


if __name__ == "__main__":
    sys.exit(main())
