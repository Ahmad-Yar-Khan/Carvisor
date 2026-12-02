# Mandi AI

A minimal used-car marketplace where AI agents do the operations work. Portfolio project for agentic AI roles: the marketplace is deliberately thin; the agents, MCP servers, policy gateway and evals are the real product.

## Architecture

Four agents, built as LangGraph graphs under a supervisor:

1. **Listing agent**: turns a seller's photos + voice note (Urdu, English or mixed) into a structured `ListingDraft`. Asks follow-up questions via LangGraph interrupts when fields are missing or photos and voice note conflict. Publishing requires seller confirmation.
2. **Pricing agent**: suggests a price range, confidence level and the 3–5 comparables used, retrieved from `market_comparables`. No ML training. Graded against `eval_holdout`.
3. **Trust & safety agent**: flags scams (price far below comparables, suspect mileage, scam language, off-platform contact, advance payment, copied photos, bad seller history). Cites policy sections retrieved via RAG over the policy document. Can flag on its own; delisting needs human approval.
4. **Buyer agent**: hybrid RAG search over active listings. The LLM splits the query into structured filters (price, city, transmission, year) and a semantic query; retrieval is SQL filters, then pgvector + Postgres full-text combined with reciprocal rank fusion, then reranking. Answers cite listing IDs. Long-term buyer preferences in the LangGraph store.

Request path:

```
UI / API → LangGraph supervisor → agent → policy gateway → MCP server → Postgres
```

- **Agents never touch the database directly.** All access goes through four MCP servers we write: `listings`, `messaging`, `market`, `users`.
- **Every tool call passes the policy gateway** (`gateway/`): per-agent tool allowlists and risk tiers (read / write / destructive) in `policies.yaml`, argument validation (no phone numbers in agent messages, rate limits), prompt-injection screening of tool outputs, an `audit_log` row for every call, and human approval (`pending_approvals` + LangGraph interrupt) for destructive actions.
- **Evals:** each agent has a dataset and metric under `evals/`, run in GitHub Actions CI (fast subset on push, full suite nightly) and logged as LangSmith experiments.
- **UI:** minimal Streamlit app with browse/search, listing detail, post an ad, moderator queue, and a role switcher instead of real login.

## Repo layout

```
agents/        LangGraph graphs, one module per agent + supervisor
mcp_servers/   listings, messaging, market, users (official MCP Python SDK)
gateway/       policy engine, policies.yaml, audit logging
rag/           embeddings, hybrid search, reranker, policy knowledge base
api/           FastAPI app
ui/            Streamlit app
data/          preprocessing, description generation, seed and scam scripts
db/            SQL migrations
evals/         datasets and eval runners per agent
docs/          architecture diagram, decisions.md
tests/         pytest suite
```

## Data

Source: PakWheels used-car dataset (61,919 raw rows; raw file in `data/raw/`, git-ignored).

`data/preprocess.py` produces, in `data/processed/` (reproducible; re-running gives identical files):

| File                      | Rows   | Purpose                                                                               |
| ------------------------- | ------ | ------------------------------------------------------------------------------------- |
| `market_data.parquet`     | 60,348 | Pricing comparables → loaded into `market_comparables`                                |
| `active_listings.parquet` | 3,004  | Cars for sale in the demo → loaded into `listings`                                    |
| `eval_holdout.parquet`    | 500    | Pricing agent test set. **Never load into any table.**                                |
| `descriptions.jsonl`      | 3,004  | Synthetic seller descriptions (Gemini), committed because they are slow to regenerate |
| `data_report.md`          |        | Every cleaning decision, drop count and distribution                                  |

Key cleaning facts:

- `city` = where the car is for sale (from the listing URL). `registered_in` = registration city/province or `unregistered`.
- Electric cars: `engine_cc` is null, `battery_kwh` is set.
- `is_price_outlier`, `is_mileage_suspect`, `dedup_group_id` are derived signals.
- Owner names, listing URLs and PakWheels ad IDs are dropped from all outputs.

## Rules

- **No eval leakage.** Eval labels (`is_price_outlier`, `dedup_group_id`, scam labels, holdout rows) must never be readable by agents: not in the `listings` table and not exposed by any MCP tool. `is_mileage_suspect` is visible on listings because a real platform would see the same mileage.
- **Privacy.** No real personal data. Users, names and phone numbers are fake.
- **No scraped images.** Photos come only from a license-free pool in `data/photos/` with `attributions.csv`. Each photo is assigned to exactly one legitimate listing.
- **Scam listings** are inserted as normal listings with nothing that reveals them; labels live only in `evals/datasets/`.
- **Destructive actions** (delist, suspend, bulk message) always go through the gateway's human-approval path, never directly.
- **Reproducibility.** Scripts use fixed random seeds, are idempotent, and support `--limit` for quick runs.
- **Decision log.** Record every significant choice in `docs/decisions.md`: what was chosen, why, and the alternatives considered.
- **Secrets** live in `.env` (git-ignored). Never print or commit keys.

## Stack

Python 3.11+, LangGraph (Postgres checkpointer), MCP Python SDK, LangChain MCP adapters, FastAPI, Postgres 16 + pgvector, Redis, LangSmith, Gemini (generation and embeddings, free tier; models configurable via env vars), Streamlit, Docker Compose, GitHub Actions, pytest.

## Status

- [x] Phase 1a: data inspection, cleaning, split, synthetic descriptions, 76 tests passing
- [ ] Phase 1b: git setup, docker compose, schema + seed, embeddings, scam listings, four MCP servers
  - [x] git, docker compose, migrations (`db/`), seed (`data/seed.py`), embeddings (`data/embed.py`, gemini-embedding-2 @ 768, local cache), 104 tests; 1,000 of 3,004 listings embedded (free-tier daily quota)
  - [ ] scam listings, four MCP servers
- [ ] Phase 2: supervisor, listing agent, pricing agent
- [ ] Phase 3: buyer agent with hybrid RAG and memory (MVP checkpoint)
- [ ] Phase 4: trust & safety agent, policy RAG, gateway, human-in-the-loop
- [ ] Phase 5: evals, CI, observability
- [ ] Phase 6: UI, deployment, README, demo video

Update this section as phases complete.
