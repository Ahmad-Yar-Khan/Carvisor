"""Knowledge MCP server (read-only): car notes and the scam-patterns guide.

Run:  python mcp_servers/knowledge/server.py   (stdio; normally started by an MCP client)

Search reuses rag/search_knowledge.py (vector + full-text, reciprocal rank fusion). When no
chunk has an embedding yet, or the query can't be embedded (no key, quota used up), it falls
back to full-text only and says so in search_mode. Connects as mandi_readonly.
"""

import contextlib
import functools
import sys
from pathlib import Path
from typing import Annotated, Literal

import psycopg
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from data import embed  # noqa: E402
from db import config  # noqa: E402
from mcp_servers.common import READ, log, tool_errors  # noqa: E402
from rag import search_knowledge as sk  # noqa: E402

mcp = FastMCP(
    "knowledge",
    instructions="Mandi AI's knowledge base: notes on 26 car models sold in Pakistan and a "
                 "guide to used-car scam patterns (SP-1 to SP-12). Every chunk lists the "
                 "sources it cites. Cite chunk ids for any pro, con or scam reason; if "
                 "nothing relevant comes back, say the knowledge base has nothing on it.",
)

Section = Literal["Overview", "Variants and specs", "Market snapshot (2025)", "Strengths",
                  "Weaknesses and common issues", "Ownership", "Who it suits"]
SECTIONS = list(Section.__args__)
Make = Annotated[str, Field(min_length=1, max_length=40, description="Car make, e.g. 'Honda'")]
Model = Annotated[str, Field(min_length=1, max_length=40, description="Car model, e.g. 'Civic'")]
Query = Annotated[str, Field(min_length=2, max_length=300)]
Limit = Annotated[int, Field(ge=1, le=5)]


def connect() -> psycopg.Connection:
    """A connection as the read-only role. Tests replace this to point at a test schema."""
    return psycopg.connect(config.readonly_database_url(), connect_timeout=5)


@functools.cache
def _cache() -> embed.EmbeddingCache:
    return embed.EmbeddingCache(embed.CACHE_PATH)


def _sources(raw: list[dict]) -> list[dict]:
    """Only what a citation needs. date is the publication date; null for undated pages."""
    return [{"id": s.get("id"), "title": s.get("title"), "publisher": s.get("publisher"),
             "date": s.get("published")} for s in raw]


def _body(content: str) -> str:
    """Chunk text without its "<Make Model> — <Section>:" first line (the fields say that)."""
    return content.split("\n", 1)[1] if "\n" in content else content


def _search(conn, query: str, k: int, **filters) -> tuple[list[sk.Hit], str]:
    """Hybrid search, or full-text only when no vector is available. Returns (hits, mode)."""
    vector = None
    has_vectors = conn.execute(
        "SELECT EXISTS (SELECT 1 FROM knowledge_chunks WHERE embedding IS NOT NULL)").fetchone()[0]
    if has_vectors:
        try:
            # The embedder prints retry notices to stdout, which would corrupt the stdio
            # protocol; send them to stderr.
            with contextlib.redirect_stdout(sys.stderr):
                vector = sk.query_vector(query, model=config.embed_model(),
                                         dim=config.embed_dim(), cache=_cache())
        except Exception:
            log.exception("query embedding failed; using full-text search only")
    hits = sk.search(conn, query, k, vector=vector, use_vector=vector is not None, **filters)
    return hits, "hybrid" if vector is not None else "text-only"


@mcp.tool(annotations=READ)
@tool_errors
def list_covered_models() -> dict:
    """List the makes and models that have car notes in the knowledge base.

    Call this first when you need to know whether the knowledge base covers a car, before
    get_note_section or search_car_knowledge with a make and model. Also returns the
    section names every note has.
    """
    with connect() as conn:
        rows = conn.execute("SELECT DISTINCT make, model FROM knowledge_chunks "
                            "WHERE source_type = 'car_note' ORDER BY make, model").fetchall()
    makes: dict[str, list[str]] = {}
    for make, model in rows:
        makes.setdefault(make, []).append(model)
    return {"models": [{"make": m, "models": ms} for m, ms in makes.items()],
            "sections": SECTIONS}


@mcp.tool(annotations=READ)
@tool_errors
def get_note_section(make: Make, model: Model, section: Section) -> dict:
    """Read one whole section of a car's note, e.g. the Weaknesses section of the Honda Civic.

    Use this when you know exactly which part of a note you need (all strengths, all
    weaknesses, ownership costs). Returns every chunk of that section in order, each with
    its id and the sources it cites. For a specific question, search_car_knowledge is
    usually better.
    """
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, make, model, content, sources FROM knowledge_chunks "
            "WHERE source_type = 'car_note' AND lower(make) = lower(%s) "
            "AND lower(model) = lower(%s) AND section = %s ORDER BY chunk_index",
            (make.strip(), model.strip(), section)).fetchall()
    if not rows:
        raise ToolError(f"No car note for {make} {model}. "
                        "Call list_covered_models to see which models have notes.")
    return {"make": rows[0][1], "model": rows[0][2], "section": section,
            "chunks": [{"id": r[0], "content": _body(r[3]), "sources": _sources(r[4])}
                       for r in rows]}


@mcp.tool(annotations=READ)
@tool_errors
def search_car_knowledge(query: Query, make: Make | None = None, model: Model | None = None,
                         limit: Limit = 5) -> dict:
    """Search the car notes for facts about a model: reliability, common problems, parts and
    running costs, variants, resale, who it suits.

    Use this for pros and cons. Never state a pro or con from memory; cite the returned
    chunk ids. Pass make and model to stay within one car (see list_covered_models). An
    empty result means the knowledge base has nothing on it: say so.
    """
    with connect() as conn:
        hits, mode = _search(conn, query, limit, make=make, model=model, source_type="car_note")
    return {"search_mode": mode,
            "results": [{"id": h.id, "make": h.make, "model": h.model, "section": h.section,
                         "content": _body(h.content), "sources": _sources(h.sources)}
                        for h in hits]}


@mcp.tool(annotations=READ)
@tool_errors
def search_scam_patterns(query: Query, limit: Limit = 5) -> dict:
    """Search the scam-patterns guide (SP-1 to SP-12) for patterns that match an ad or a
    seller's behaviour, e.g. "token money before viewing" or "seller is abroad".

    Use this when checking an ad for scam risk; cite the returned ids (e.g. "scam/SP-2#1")
    for every reason. For each matched pattern, `lookalikes` adds its "Legitimate
    look-alikes" chunk: honest situations that look similar. Check them before flagging,
    so a cheap-but-legit or urgent-but-legit ad isn't called a scam.
    """
    with connect() as conn:
        hits, mode = _search(conn, query, limit, source_type="scam_guide")
        shown = {h.id for h in hits}
        sp_ids = list(dict.fromkeys(h.sp_id for h in hits))
        extra = conn.execute(
            "SELECT id, sp_id, section, content, sources FROM knowledge_chunks "
            "WHERE source_type = 'scam_guide' AND chunk_kind = 'lookalike' AND sp_id = ANY(%s) "
            "ORDER BY array_position(%s, sp_id)", (sp_ids, sp_ids)).fetchall()
    return {
        "search_mode": mode,
        "results": [{"id": h.id, "sp_id": h.sp_id, "pattern": h.section,
                     "chunk_kind": h.chunk_kind, "content": _body(h.content),
                     "sources": _sources(h.sources)} for h in hits],
        "lookalikes": [{"id": r[0], "sp_id": r[1], "pattern": r[2], "content": _body(r[3]),
                        "sources": _sources(r[4])} for r in extra if r[0] not in shown],
    }


if __name__ == "__main__":
    mcp.run()   # stdio transport
