# Mandi AI

A car buying and selling copilot for Pakistan. Sellers voice-note their car's specs and get a pricing report plus a ready-to-post ad. Buyers describe what they want and get price ranges, matching listings, pros and cons, and a scam check on any ad they paste. Agents can take real actions (emailing a seller, booking a viewing), but only with the user's approval.

This is a portfolio project for agentic AI roles. Mandi AI does **not** replace PakWheels or host listings. It reasons over a **PakWheels market snapshot (2025)**. The agents, MCP servers, policy gateway and evals are the real product.

## Architecture

Four agents, built as LangGraph graphs under a supervisor that routes by user intent:

1. **Listing agent (sellers):** turns a voice note (Urdu, English or mixed), plus optional photos, into structured specs and a ready-to-post ad for PakWheels or OLX. Asks follow-up questions via LangGraph interrupts when fields are missing or the photos and voice note conflict.
2. **Pricing agent (sellers and buyers):** produces a pricing report: price range, confidence level, the 3–5 comparables used from `market_comparables`, and the reasoning (mileage, year, variant, city, registration versus the market). No ML training. Graded on `eval_holdout` against a median-price baseline.
3. **Buyer agent:** turns needs ("family car under 35 lakh for Lahore") into price ranges per model, matching snapshot listings, and pros and cons. Uses hybrid RAG over listings: the LLM splits the request into structured filters and a semantic query; retrieval is SQL filters, then pgvector + Postgres full-text with reciprocal rank fusion, then reranking. Pros and cons come **only** from the car knowledge base (document RAG), with citations, never from model memory. Remembers user preferences in the LangGraph store.
4. **Ad checker (trust & safety):** the user pastes any car ad's text (and optionally price and specs) and gets a scam-risk report: price versus the market, red-flag language (advance payment, off-platform contact, urgency, overseas seller), mileage plausibility, and spec contradictions. Every reason cites a section of the scam-patterns guide. Pasted ad text is untrusted input and is screened for prompt injection.

Actions with real side effects, all requiring user approval:

- Draft and send a message or offer to a seller (Gmail MCP server).
- Book a viewing or car inspection (Google Calendar MCP server).
- Low-risk writes without approval: saving preferences, saved searches and reports.

In the demo, outgoing email and calendar invites go only to allowlisted test addresses.

Request path:

```
UI / API → LangGraph supervisor → agent → policy gateway → MCP server → Postgres / Google APIs
```

- **Agents never touch the database or external APIs directly.** All access goes through MCP servers.
- **Our MCP servers:**
  - `market`: `search_listings`, `get_listing`, `get_comparables`, `get_price_stats` (read-only)
  - `knowledge`: `search_car_knowledge`, `search_scam_patterns`
  - `users`: `get_profile`, `save_preferences`, `save_report`, `get_history`
- **Third-party MCP servers:** Gmail and Google Calendar, to show consuming existing servers as well as building our own.
- **Policy gateway** (`gateway/`): per-agent tool allowlists and risk tiers (read / write / external) in `policies.yaml`. External actions require human approval (`pending_approvals` + LangGraph interrupt). It also validates arguments (recipient allowlist, rate limits, no personal data leaking into messages), screens tool outputs and pasted ad text for prompt injection, and writes an `audit_log` row for every call.
- **Evals:** each agent has a dataset and metric under `evals/`, run in GitHub Actions CI (fast subset on push, full suite nightly) and logged as LangSmith experiments.
- **UI:** minimal Streamlit app with a seller flow, a buyer chat, an ad-checker box, an approvals panel, and an audit log view.

## Repo layout

```
agents/        LangGraph graphs: supervisor, listing, pricing, buyer, ad_checker
mcp_servers/   market, knowledge, users (official MCP Python SDK)
gateway/       policy engine, policies.yaml, audit logging, approvals
rag/           embeddings, hybrid search, reranker, knowledge-base ingestion
knowledge/     car knowledge notes and the scam-patterns guide (source documents)
api/           FastAPI app
ui/            Streamlit app
data/          preprocessing, description generation, seed, embedding, eval-set scripts
db/            SQL migrations
evals/         datasets and eval runners per agent
docs/          architecture diagram, decisions.md
tests/         pytest suite
```

## Data

Source: PakWheels used-car dataset (61,919 raw rows; raw file in `data/raw/`, git-ignored, never committed). Prices are treated as of **2025**, the snapshot date.

`data/preprocess.py` produces, in `data/processed/` (reproducible; re-running gives identical files):

| File                      | Rows   | Purpose                                                                                        |
| ------------------------- | ------ | ---------------------------------------------------------------------------------------------- |
| `market_data.parquet`     | 58,857 | Pricing comparables → `market_comparables`                                                     |
| `active_listings.parquet` | 3,004  | Snapshot listings the buyer agent searches → `listings` (read-only)                            |
| `eval_holdout.parquet`    | 496    | Pricing agent test set (500 drawn; audit fixes, D34). **Never load into any table.**           |
| `descriptions.jsonl`      | 3,004  | Synthetic seller descriptions (Gemini), used for semantic search and as ad-checker test inputs |
| `data_report.md`          |        | Every cleaning decision, drop count and distribution                                           |

Key cleaning facts:

- `city` = where the car was for sale (from the listing URL). `registered_in` = registration city/province or `unregistered`.
- Electric cars: `engine_cc` is null, `battery_kwh` is set.
- `is_price_outlier` (per variant group, D34), `is_mileage_suspect`, `dedup_group_id` are derived signals.
- Market data has no junk prices or mileages and one row per relisting group (D34). Active listings are frozen: never change their membership or IDs.
- Price date: `PRICE_DATE_YEAR = 2025` in `db/config.py`; reports quote `PRICE_BASIS` ("based on 2025 market data").
- Car age is always `car_age(year)` in `db/config.py` (= 2025 - model year); no age column is stored (D35).
- Owner names, listing URLs and PakWheels ad IDs are dropped from all outputs.
- Embeddings: `gemini-embedding-2`, with a local cache so database resets cost no quota.

Database tables (copilot scope, migrations 001-006): `users` (3 demo users, emails from `DEMO_EMAIL_ALLOWLIST`), `listings` (read-only snapshot, `listed_at` in late 2025), `market_comparables`, `knowledge_chunks` (embedded knowledge base, stable text ids), `saved_reports`, `audit_log`, `pending_approvals` (`action_type`, `target`, `payload`). Migrations are append-only: never edit an applied one.

## Rules

- **Snapshot honesty.** Listings are a 2025 snapshot, not live ads. Say so in the UI and README. Never link to or scrape live PakWheels pages.
- **Synthetic descriptions** are never shown to users as real PakWheels ad text. Show attributes, or label descriptions as generated.
- **Grounded claims.** Pros, cons and scam reasons must cite the knowledge base. If the knowledge base has nothing, the agent says so.
- **No eval leakage.** Eval labels (`is_price_outlier`, `dedup_group_id`, scam labels, holdout rows) must never be readable by agents: not in agent-visible tables and not exposed by any MCP tool. `is_mileage_suspect` may be visible, because anyone could see the same mileage.
- **Privacy.** No real personal data. Demo users and contact details are fake; outgoing actions go only to allowlisted test addresses.
- **No scraped content.** The knowledge base is written by us or taken from license-friendly sources (e.g. Wikipedia, CC BY-SA, with attribution recorded). No PakWheels reviews or forum text. Test photos come only from a license-free pool with `attributions.csv`.
- **External actions** (email, calendar) always go through the gateway's approval path, never directly.
- **Reproducibility.** Scripts use fixed random seeds, are idempotent, and support `--limit` for quick runs.
- **Decision log.** Record every significant choice in `docs/decisions.md`: what was chosen, why, and the alternatives considered.
- **Secrets** live in `.env` (git-ignored). Never print or commit keys.

## Evals

| Agent      | Dataset                                                                       | Metrics                                                                                                |
| ---------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| Pricing    | 500 holdout cars + a harder slice (rare models, imported, old cars)           | Mean absolute error, % of real prices inside the predicted range, improvement over the median baseline |
| Listing    | Voice-note transcripts and ~30 labeled photos with known specs                | Field-level accuracy                                                                                   |
| Buyer      | ~40 requests with expected listings and expected knowledge citations          | Recall@5, groundedness (LLM-as-judge), citation correctness                                            |
| Ad checker | Scam ads, clean ads and hard negatives (cheap-but-legit, urgent-but-legit)    | Precision, recall, correct pattern cited                                                               |
| Gateway    | Prompt-injection attempts, disallowed tool calls, unapproved external actions | Block rate, approval enforced                                                                          |

## Stack

Python 3.11+, LangGraph (Postgres checkpointer), MCP Python SDK, LangChain MCP adapters, FastAPI, Postgres 16 + pgvector, Redis, LangSmith, Gemini (generation and embeddings; models configurable via env vars), Gmail and Google Calendar MCP servers, Streamlit, Docker Compose, GitHub Actions, pytest.

## Status

- [x] Phase 1a: data inspection, cleaning, split, 3,004 synthetic descriptions
- [ ] Phase 1b: foundation
  - [x] Git, Docker Compose (Postgres + pgvector, Redis), migrations, seed, 121 tests passing
  - [ ] Embeddings (2,750 / 3,004; daily quota used up on 5 December 2026; run `make embed` to resume)
  - [x] Clean git history (raw CSV, parquet and .pyc removed from all commits; see D32)
  - [x] Rescope schema and seed to the copilot (migrations 004-005, D33; embeddings kept)
  - [x] Data audit fixes 3, 4, 5, 7 (D34; holdout 496); fix 1 dropped; fix 6 waits for the pricing agent
  - [x] Small fixes: audit risk tiers read/write/external (migration 006, D36); car age from the 2025 price date (D35)
  - [ ] Ad-checker eval set: scam ads, clean ads, hard negatives, injection cases (fix 2: scam ads must not differ from real ads in writing style)
  - [ ] Knowledge base: car notes for 26 models (knowledge/models.yaml, D37) + scam-patterns guide, chunked and embedded
    - [x] Model list; market facts script (data/build_market_facts.py, D38)
    - [ ] Car notes: 26 / 26 drafted (Corolla approved as template; batches 1-5 awaiting review; checkpoint-2 corrections applied, D43)
    - [ ] Scam-patterns guide: SP-1 to SP-12 written with 25 cited sources (draft, awaiting review; D42)
    - [x] Ingestion: rag/ingest_knowledge.py + rag/search_knowledge.py (hybrid, RRF), migration 007, D44; 214 chunks loaded with search_tsv; embeddings 214 / 214
  - [x] MCP servers: market, knowledge, users (FastMCP, stdio, mcp<2; D46). Market and knowledge connect as `mandi_readonly` with column-level grants (migration 008, D45); preferences in `users.preferences` (migration 009). Claude Desktop setup: docs/mcp_setup.md. 150 tests passing
- [ ] Phase 2: supervisor, listing agent, pricing agent (+ quick holdout check against the baseline)
  - [ ] Pricing agent (agents/pricing/, D47): graph, interrupt loop, MCP client, grounded report, save, CLI, tests and evals/pricing_quick_check.py done; parse_specs, fetch_comparables and compute_price_range written (192 tests passing, 3 Gemini integration tests passing). get_comparables matches longer model names (D48) and filters by variant (D49). evals/pricing_holdout.py (no LLM, D50): MAPE 8.2% vs 9.9% median baseline on all 496 cars. Open: "high" confidence is unreachable with get_comparables' limit of 10; year adjustment for widened searches; range width
- [ ] Phase 3: buyer agent with hybrid RAG, knowledge citations and memory (MVP checkpoint)
  - [ ] Buyer agent (agents/buyer/, D51): graph with intent routing, budget interrupt, multi-turn follow-ups, evidence ids (M/L/K), compose + deterministic verifier loop (2 retries, then strip), rendered sources, preference memory (users server), interactive CLI, evals/buyer_quick_check.py; shared code moved to agents/common/. Market: get_affordable_models (stub, D52), buyer filters on search_listings; gateway/tool_registry.yaml. 281 tests passing, 40 failing until written (17 affordable models, 14 parse_request, 9 route_by_intent). To write: get_affordable_models, parse_request, route_by_intent; then the requests in evals/datasets/buyer_requests.jsonl (2 examples) and a quick-check run. Not yet: hybrid listing search (pgvector + RRF + reranker)
- [ ] Phase 4: ad checker, policy gateway, approved actions via Gmail and Calendar MCP
- [ ] Phase 5: full evals, CI, observability
  - [x] CI (.github/workflows/ci.yml, D53): pytest on every push and on PRs into main, with a Postgres + pgvector service; data tests skip (no parquet in git), integration tests off. The 3 stub test files are --ignored until written: delete each line as its function lands
  - [ ] Nightly job: full evals and integration tests, logged to LangSmith
- [ ] Phase 6: UI, deployment, README, demo video

Update this section as work completes.
