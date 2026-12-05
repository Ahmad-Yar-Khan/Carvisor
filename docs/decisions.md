# Decision log

Every significant choice: what was chosen, why, and what else was considered. Newest sections at the bottom. Numbers come from `data/processed/data_report.md`.

---

## Phase 1a: data cleaning and split

### D1. Source data: PakWheels used-car dataset, raw file not committed

- **Chosen:** the public PakWheels scrape (61,919 rows). The raw CSV lives in `data/raw/` and is git-ignored.
- **Why:** real Pakistani market prices, makes and cities make the pricing and search agents meaningful. Not redistributing the raw scrape avoids licence questions and keeps the repo small.
- **Alternatives:** fully synthetic cars (no realistic price structure, so the pricing eval would be meaningless); a western dataset such as Craigslist (wrong market, no Urdu angle).

### D2. Privacy: owner names, URLs and ad IDs never leave the preprocessing step

- **Chosen:** `Owner nam` is excluded at read time (`usecols`). `url` and `Ad Reference` are used only internally (city, make/model slug, dedup) and are not written anywhere. `listing_id` = `ML-` + SHA-256 of the ad's content columns.
- **Why:** the project rule is no real personal data. A content hash is stable across runs but can't be reversed to a PakWheels ad.
- **Alternatives:** dropping columns after load (they could still leak into logs or reports); sequential IDs (not stable if the input changes).

### D3. Duplicates removed before the split; a looser `dedup_group_id` kept as a label

- **Chosen:** drop repeated ad IDs (8, keep last) and exact reposts that differ only in ad ID/URL (152, keep first). Add `dedup_group_id` (same name, year, mileage, city, colour, engine, transmission; price ignored) to catch relistings at a new price. 835 groups / 1,740 rows.
- **Why:** exact copies would inflate comparables and leak between holdout and market data. The looser key is a duplicate-listing signal the trust & safety agent should find on its own, so it is an eval label, not a listing column.
- **Alternatives:** dropping every row in a loose group (loses real relisting behaviour); fuzzy text matching (slow, harder to reproduce).

### D4. Price parsing with exact decimals; "Call for price" rows dropped

- **Chosen:** `lacs` x 100,000, `crore` x 10,000,000 using `Decimal`, stored as integer `price_pkr`. 842 rows without a price dropped.
- **Why:** float arithmetic gives values like 2,389,999. Rows with no price are useless as comparables and as listings.
- **Alternatives:** imputing the price from comparables (would put invented labels into the pricing data).

### D5. Plausibility ranges: year 1950-2026, engine 600-8,000 cc, mileage 0-1,000,000 km

- **Chosen:** drop the 2 rows with year 1900 and the 67 non-electric rows with engine size outside 600-8,000 cc. Keep low mileage.
- **Why:** these are data-entry errors (extra digit, placeholder). Low mileage on an old car is a scam signal, so it is flagged rather than dropped.
- **Alternatives:** capping or fixing values (guesswork); dropping low-mileage rows (removes a signal the trust & safety agent needs).

### D6. Make / model / variant from the URL slug

- **Chosen:** the URL's make-model slug marks where the model ends in the name. The make is the longest prefix from a curated list of 72 makes. Canonical spellings (Mercedes-Benz, Kia, Land Rover for Range Rover). The most common spelling wins for a model.
- **Why:** names like "Toyota Corolla Altis Grande X CVT-i 1.8" have no fixed word count for the model. The slug is the site's own split, so 0 rows disagree and 0 are unparseable.
- **Alternatives:** first-two-words heuristic (wrong for "Land Cruiser", "Wagon R"); an LLM parser (slow, not deterministic).

### D7. Electric cars: `battery_kwh` instead of `engine_cc`

- **Chosen:** 471 rows with engine size in kWh keep `battery_kwh` and have a null `engine_cc`.
- **Why:** mixing kWh and cc in one column would break range filters and pricing comparisons.
- **Alternatives:** dropping EVs (they are a growing, interesting segment).

### D8. `is_mileage_suspect` is visible to agents

- **Chosen:** `car_age >= 2 and mileage_km < 1,000` (1,370 rows). Stored on listings.
- **Why:** a real platform sees the same mileage, so this is not a label leak. It is a simple heuristic, not ground truth.
- **Alternatives:** hiding it like the price outlier flag (but agents could recompute it trivially from visible fields anyway).

### D9. City = where the car is for sale; Province renamed to `registered_in`

- **Chosen:** `city` comes from the listing URL. Only true spelling variants are merged (e.g. `dgkhan` -> Dera Ghazi Khan); neighbourhoods and nearby towns stay separate. `Province` becomes `registered_in`, with `unregistered` for un-registered cars. Cities with < 70 rows are grouped as `other` only for stratification.
- **Why:** the buyer agent filters on where the car is. Registration city matters to Pakistani buyers (Islamabad/Lahore numbers) and is a separate fact.
- **Alternatives:** merging neighbourhoods into their city (loses detail, and is a judgment call for each one).

### D10. Colours mapped to 11 base colours; raw text kept

- **Chosen:** `color_base` in {white, black, silver, grey, red, blue, green, brown, beige, gold, other}; the last colour word wins. `color_raw` kept.
- **Why:** search needs a small vocabulary ("white car"); display needs the seller's wording ("Teffeta White").
- **Alternatives:** an LLM colour normaliser (not deterministic).

### D11. Price outliers flagged, not dropped, and kept away from agents (rule revised in D34)

- **Chosen:** per make+model+year group with >= 5 rows, rows outside 1.5 x IQR get `is_price_outlier` (2,127 rows). The flag is kept in the data files and in `market_comparables`. It is not on `listings`, and no MCP tool returns it to an agent.
- **Why:** the trust & safety agent must detect underpriced cars from comparables itself; giving it the label would make its eval meaningless. Whether the `market` MCP server may use the flag internally (e.g. to drop outliers from comparables without returning it) is decided when that server is built.
- **Alternatives:** dropping outliers (removes real market variance and the scam-detection signal); flagging only low outliers.

### D12. Pricing holdout: 500 rows, stratified, with guaranteed comparables (496 after D34)

- **Chosen:** eligible rows are not price outliers, not in any dedup group, and have >= 5 other rows with the same make+model and year +-1. Stratified by make and price band with systematic sampling over a seeded hash. Each pick is checked to keep >= 5 comparables after all holdout rows are removed. The holdout is never loaded into any table.
- **Why:** a fair test set for the pricing agent needs cars that can actually be priced from comparables, and no near-duplicates of a holdout car may be left in the comparables.
- **Alternatives:** a random 500 (rare models with no comparables would dominate the error); a time-based split (the dataset has no listing dates).

### D13. Active listings: 3,004 rows drawn from market data

- **Chosen:** at most one row per `dedup_group_id`, stratified by make, city group and price band, with a floor of 40 rows for popular models. Active listings are also in `market_data`.
- **Why:** ~3,000 listings is enough for realistic search while keeping embedding costs inside the free tier. The floor ensures queries like "automatic Corolla in Lahore" return results. Keeping active listings in market data mirrors a real platform, where current ads are part of market history; the pricing agent must exclude the listing's own `listing_id` from its comparables.
- **Alternatives:** loading all 60k as listings (slow to embed, noisy demo); removing active listings from market data (weaker comparables for exactly the popular models).

### D14. Determinism

- **Chosen:** seed 42 used as a salt in SHA-256 ordering of `listing_id`s, a fixed reference year of 2026, no wall-clock time, outputs sorted by `listing_id`.
- **Why:** re-running gives byte-identical files, so data files don't need to be committed and evals are stable.
- **Alternatives:** `numpy.random` sampling (order depends on row order and library version).

---

## Phase 1a: synthetic seller descriptions

### D15. Synthetic descriptions from Gemini, committed as `descriptions.jsonl`

- **Chosen:** `data/generate_descriptions.py` writes one description per active listing with Gemini (free tier, model set by `MANDI_LLM_MODEL`) through its OpenAI-compatible endpoint. Results are cached in `descriptions.jsonl`, which is committed. The parquet files are not.
- **Why:** the dataset has no free-text descriptions, and both search and scam detection need them. Generation takes hours under free-tier rate limits, while the parquet files rebuild in seconds from `preprocess.py`.
- **Alternatives:** template descriptions (too uniform for semantic search to mean anything); a paid model (cost); committing the parquet files too (binary churn in git).

### D16. Style chosen by code, not by the model

- **Chosen:** language (40% English, 30% Roman Urdu, 30% mixed), length (one line / short / detailed), seller type (80% private, 20% dealer) and seller details ("second owner", "token tax paid") are picked from a seeded hash of `listing_id`. Details are filtered so they fit the row (no "first owner" on a 30-year-old car, no "auction sheet" on a local car).
- **Why:** reproducible, controlled mix that matches the Urdu/English requirement, and the details never contradict the data.
- **Alternatives:** letting the model choose (drifts to English and to the same few phrases).

### D17. Every description is fact-checked against its row

- **Chosen:** a rule-based checker rejects descriptions that state a different year, mileage, price, engine size, transmission, fuel, assembly, city or registration, that include contact details, or that add condition claims not in the details. Failures are retried individually with the error spelled out (up to 3 attempts); descriptions that still fail are not cached.
- **Why:** a description that contradicts its listing would corrupt both search results and scam-detection evals (e.g. a fake "mileage mismatch").
- **Alternatives:** an LLM judge (slower, uses quota, not deterministic); no check.
- **Result:** 80 of 3,004 descriptions (2.7%) were rejected at least once; the final set re-checks with 0 failures. The last 2 listings were blocked by a checker false positive (the "Pindi" alias for Rawalpindi matched inside "Pindi Bhattian" and "Pindi Gheb"). The checker now blanks out the car's own city and registration before looking for other cities.
- **Stats** are written into `data_report.md` by the generator itself (also on `--merge-only`), so they stay reproducible from the committed cache.

### D18. Descriptions tied to a facts hash

- **Chosen:** each cache line stores a `facts_hash` of the facts sent to the model. A description is used only if the hash still matches the row.
- **Why:** if preprocessing changes a listing, its stale description is dropped automatically instead of contradicting the new data.
- **Alternatives:** keying only on `listing_id` (silently stale).

---

## Repository

### D19. What is committed

- **Chosen:** git-ignore `.env`, `data/raw/`, `data/processed/*.parquet`, `__pycache__`, `.venv`. Commit `descriptions.jsonl`, `data_report.md` and `parse_issues.csv`.
- **Why:** parquet files are reproducible from the script; descriptions are slow to regenerate; the report documents every cleaning step.
- **Alternatives:** Git LFS for data (extra setup for little gain at this size).
- **Note:** the two commits made before this decision originally contained the raw CSV and parquet files. They were removed from all of history in D32.

---

## Phase 1b: database and seed data

### D20. Plain SQL migrations with a small runner

- **Chosen:** numbered `.sql` files in `db/migrations/`, applied in order by `db/migrate.py`, each in a transaction and recorded in `schema_migrations` with a checksum. `--reset` drops the `public` schema.
- **Why:** the schema is the contract the MCP servers are built against, so it should be readable SQL. No ORM is needed because agents never touch the database directly.
- **Alternatives:** Alembic (autogenerate needs SQLAlchemy models we don't otherwise have); a single `schema.sql` (no upgrade path).

### D21. Embedding model: `gemini-embedding-2` at 768 dimensions

- **Chosen:** `gemini-embedding-2` (GA, checked against the API's model list on 2026-12-01), `output_dimensionality=768`. Model and size come from `MANDI_EMBED_MODEL` / `MANDI_EMBED_DIM`; the migration runner writes the size into `vector(N)`.
- **Why:** it is the current Gemini embedding model, it is on the free tier, and it is multimodal, so listing photos can later share a vector space with the text. 768 dimensions are one of the recommended sizes. They keep the HNSW index small, and pgvector's HNSW limit for `vector` is 2,000 dimensions, which rules out the 3,072 default. The model renormalises truncated vectors; the script normalises anyway, so `gemini-embedding-001` works as a drop-in.
- **Gotchas found while testing:** `gemini-embedding-2` merges a plain list of strings into *one* embedding; each text must be its own `Content` to get one vector per text. It has no `task_type`; the task goes into the text instead: documents as `title: … | text: …` and queries as `task: search result | query: …` (`embed.query_input`). The buyer agent must use the same query format.
- **Alternatives:** `gemini-embedding-001` (text-only, needs manual normalisation); 1,536 or 3,072 dims (`halfvec` or no HNSW index, for little gain on 3k short ads); a local model such as bge-m3 (better offline, but a heavy dependency and slow on a laptop CPU).

### D22. What is embedded, and when to re-embed

- **Chosen:** title + city + registration + mileage + transmission + fuel + engine/battery + assembly + body + colour + features + description. **Price is not embedded.** Each row stores `embedding_hash` = hash(model, dim, text); `embed.py` re-embeds only rows whose hash differs.
- **Why:** price is a hard filter in SQL and changes often; leaving it out means a price edit doesn't need a new embedding. The hash makes re-runs cheap and catches description edits, model changes and dimension changes without a separate "dirty" flag.
- **Alternatives:** re-embedding when `embedding IS NULL` only (misses edits); embedding the description alone (loses attributes such as "Islamabad registered" that buyers search for).

### D23. Full-text search with the `simple` configuration, as a generated column

- **Chosen:** `search_tsv` is `GENERATED ALWAYS AS (setweight(to_tsvector('simple', title), 'A') || setweight(to_tsvector('simple', description), 'B')) STORED`.
- **Why:** descriptions are English, Roman Urdu and a mix of both. The English stemmer would mangle Roman Urdu ("gari", "chali") and drop English stopwords that don't exist in Urdu, while exact tokens (model codes such as "GLi", "VVTi", "1.8") are what keyword search is best at. Semantic search covers morphology. A generated column can't drift from the text.
- **Alternatives:** the `english` configuration; a trigger-maintained column.

### D24. Listing IDs and labels

- **Chosen:** `listings.id` is the `ML-…` ID from preprocessing, so eval datasets can refer to listings by ID. `listings` has no `is_price_outlier` or `dedup_group_id` columns. `market_comparables` keeps `is_price_outlier` with a column comment saying no MCP tool may return it. `eval_holdout` IDs are checked against the inputs before seeding and against the database in tests.
- **Why:** project rule: eval labels must never be readable by agents.
- **Planned:** enforce this in the database too, by giving the `market` MCP server a Postgres role without SELECT on that column (Phase 1b, MCP servers).

### D25. Fake users: 501 sellers (138 dealers), 200 buyers, 3 moderators (superseded by D33)

- **Chosen:**
  - Each listing goes to a seller in its own city.
  - Listings whose synthetic description is dealer-style ("available at our showroom") go to dealer accounts (business names such as "Al-Madina Motors"); the rest go to private sellers. `users.seller_type` records which, an addition to the requested columns.
  - Per city there is about one dealer per 8 dealer-style listings; the number of private sellers is tuned so the total is close to 500.
  - Every seller has at least one listing; the rest are spread with a mild, capped skew (private sellers: median 6, max 28).
- **Why:** dealer-style text under a private account would be an accidental scam signal. With 3,004 listings and ~500 sellers, private sellers hold several cars each; that is a limit of the requested size, not a design goal.
- **Alternatives:** random assignment within the city (breaks the dealer/private match); more sellers (the plan asked for ~500).

### D26. Fake phone numbers in the 039x range (superseded by D33)

- **Chosen:** `039X-XXXXXXX`, unique, seeded.
- **Why:** it looks like a Pakistani mobile number (so phone-number detection in the gateway can be tested realistically), but no Pakistani operator uses the 039x prefixes, so a seeded number can't belong to a real person.
- **Alternatives:** random 03xx numbers (could hit real people); obviously fake numbers like 0000-0000000 (unrealistic for detection tests).

### D27. Bad-history sellers: 5%, via new accounts and prior reports (superseded by D33)

- **Chosen:** 25 private sellers. About half have accounts 0-6 days old, with their listings created after sign-up. About half (plus some of the new ones) have 1-2 prior reports from buyers (advance payment, off-platform contact, suspected scam, wrong details), open or reviewed by a moderator. Three dismissed reports on normal sellers' listings are added so that a report alone doesn't prove anything.
- **Why:** gives the trust & safety agent realistic seller-history signals without a label column. Scam listings (Phase 1b, next step) can then be attached to these accounts or to clean ones, so that history is a useful signal but not a give-away.
- **Alternatives:** a `bad_history` boolean on users (a label leak).

### D28. Timestamps relative to a reference date (superseded by D33)

- **Chosen:** `seed.py --as-of YYYY-MM-DD` (default: today). Listings are spread over the 60 days before it, and accounts and messages are placed relative to it. All offsets come from fixed seeds.
- **Why:** the demo should look current ("listed 3 days ago"), and the same `--as-of` reproduces identical rows. `account_age_days` is as of the seed date.
- **Alternatives:** a fixed date (the demo looks stale over time); `now()` with random offsets (not reproducible).

### D29. Idempotent seeding by fixed IDs

- **Chosen:** users, messages and reports get explicit IDs from the generator; identity sequences are moved past them. Without `--reset`, rows are inserted or (for listings and comparables) refreshed by ID. A listing's status, `created_at` and embedding are kept. A second run produces byte-identical tables. Market comparables are loaded with `COPY` in batches of 5,000 through a staging table.
- **Why:** re-running a script must not duplicate data or wipe moderation state; the full seed takes ~25 s.
- **Alternatives:** truncate and reload every time (destroys app-created rows and embeddings).

### D30. No Docker on the development machine yet (since resolved: Docker Desktop is installed)

- **Chosen:** `docker-compose.yml` uses `pgvector/pgvector:pg16` and `redis:7-alpine`. The schema, seed and tests were verified against a local Postgres 16.2 + pgvector 0.6.2 started with the `pgserver` Python package, since Docker isn't installed on this machine yet.
- **Why:** to verify the migrations and seed against a real Postgres without blocking on a Docker install.

### D31. Local embedding cache, because the free tier counts every text

- **Found:** the first full `embed.py` run stopped at exactly 1,000 listings with `429 RESOURCE_EXHAUSTED` (`EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier`, limit 1,000). The free tier counts **each text** as a request, even when 50 are sent in one call, so batching saves round-trips but not quota. 3,004 listings take three days of free quota.
- **Chosen:** every vector is also written to `data/processed/embeddings_cache.parquet` (git-ignored, ~3.7 MB per 1,000), keyed by `embedding_hash`. `embed.py` restores cached vectors into the database before calling the API, and copies any database embeddings missing from the cache into it. A daily-quota 429 stops the run at once and reports when the quota resets; per-minute 429s still back off and retry.
- **Why:** `make db-reset seed embed` would otherwise cost three more days of quota. With the cache, a reset restores everything in seconds and only new or edited listings use the API. The same quota will be shared by scam listings, buyer queries and nightly evals.
- **Alternatives:** enabling billing (cheap, but the project is meant to run on the free tier); a local embedding model (no quota, but a ~1 GB dependency, slow on CPU, weaker on Roman Urdu); committing the cache to git (could be done later if a reviewer should skip embedding entirely; ~11 MB of binary for the full set).
- **Bug fixed at the same time:** per-batch commits used `conn.transaction()`, which is only a savepoint once a transaction is open, so nothing was committed until the script exited. Batches now call `conn.commit()`; `tests/test_db.py::test_embed_commits_each_batch` guards it.

---

## Repository: history rewrite

### D32. Raw data removed from all of git history (all commit hashes changed)

- **Chosen:** before the first push, `git filter-repo --invert-paths` removed `data/raw/`, `data/PakWheels Dataset.csv`, `data/processed/*.parquet` and every `__pycache__/` / `*.pyc` from all 6 commits. The commit count and messages are unchanged, and the current tree is identical, but **every commit hash changed** (e.g. HEAD `3b6e67b` → `bee5ce1`). The repository went from 8.3 MB to 416 KB (`.git`).
- **Why:** the first two commits held the raw PakWheels CSV (two identical copies, 23 MB each), `market_data.parquet` (60k cleaned PakWheels rows) and `eval_holdout.parquet`. Untracking them in a later commit (D19) left them readable in history. Publishing that would redistribute the raw scrape (D1) and expose the pricing holdout, breaking the no-eval-leakage rule. With no remote yet, rewriting cost nothing beyond the hash change.
- **Audit before the rewrite:** `.env` was never committed, and no history revision contains `AIza` (the Gemini key prefix). The only key-like line is the placeholder in `.env.example`. `parse_issues.csv` (31 rows of model names, no raw data) and the synthetic `descriptions.jsonl` were kept.
- **Safety:** a full `git bundle` of the old history and copies of the raw CSVs and parquet files were stored outside the repository before rewriting. Gotcha: `filter-repo` ends with `git reset --hard`, which discarded an uncommitted edit; it was restored from the backup copy.
- **Alternatives:** leaving history as is (the raw data stays public forever once pushed); BFG Repo-Cleaner (needs Java, and filter-repo is the tool the git project recommends); squashing everything into one fresh commit (loses the project's history).

---

## Copilot pivot

### D33. Database rescoped to the copilot (migrations 004 and 005)

- **Chosen:** two new migrations; 001-003 are unchanged, so an existing database upgrades in place and a fresh one runs all five.
  - **Dropped:** `messages`, the seller `reports` table and `listing_photos`. `users` loses `phone`, `role`, `seller_type` and `account_age_days`, and all 704 seeded sellers, buyers and moderators are deleted.
  - **`listings`** becomes a read-only snapshot: `seller_id`, `status` and `updated_at` are dropped, `created_at` is renamed to `listed_at`, and the "drafts may be incomplete" check is replaced by a plain core-facts check. The migration only ALTERs `listings`, so the table, its embedding columns, the HNSW and GIN indexes and the 1,000 existing embeddings survive (checked by an md5 over every `id || embedding` before and after: identical).
  - **`users`** is demo users only: `id, name, email, city, created_at`. `data/seed.py` inserts 3 of them with the first three addresses on `DEMO_EMAIL_ALLOWLIST`. The email unique constraint is deferred, so reordering the allowlist and re-seeding doesn't trip it mid-update. Without the variable, the seed uses `@example.com` addresses, a domain reserved by RFC 2606 that can't reach a real inbox.
  - **New `saved_reports`** (`kind` in pricing / buyer / ad_check, `input` and `output` as jsonb) replaces the old `reports` name, which meant buyer complaints against sellers.
  - **New `knowledge_chunks`**, empty for now, with HNSW and GIN indexes. Ids are stable text keys (e.g. `car/toyota-corolla#reliability-1`), not a sequence, because agents cite chunk ids and the buyer eval stores expected citations; re-ingesting must not renumber them. It also has `embedding_model`, `embedding_hash` and `embedded_at`, beyond the requested columns, so the knowledge base can reuse the hash-based re-embedding and local cache of D22/D31. `search_tsv` uses the `simple` configuration like listings (D23), so one tsquery works on both tables.
  - **`pending_approvals`** gains `action_type` (send_email | create_event), `target` and `payload`. `audit_log` is unchanged.
- **Listing dates:** the seed now owns every listing column, and `listed_at` is a fixed per-listing date in the 60 days before 2025-12-31 (`--as-of` changes the window). Before, dates were relative to the day of seeding (D28), so a 2025 snapshot showed "listed 3 days ago" in December 2026, which contradicts the snapshot-honesty rule. Dates no longer depend on a seller's sign-up or on `--limit`. `listed_at` is not part of the embedding text, so the change didn't invalidate any embedding.
- **Why:** Mandi AI no longer hosts listings (see CLAUDE.md). Sellers, messages, moderators and reports against sellers only made sense for a marketplace, and keeping them would leave dead tables and fake personal data the copilot never uses.
- **Alternatives:** editing 002/003 and resetting (simpler SQL, but it would throw away the embeddings already paid for, and break the "migrations are append-only" contract of D20); keeping `status` with a single 'snapshot' value (a column that can never change says nothing).
- **Supersedes:** D25-D28 (sellers, phone numbers, bad-history sellers, timestamps relative to the seeding date). With no seller accounts there is no seller history; the ad checker works from the pasted ad text alone.

## Data audit fixes

### D34. Audit fixes 3, 4, 5 and 7, applied after the split so active listings never change

- **Constraint:** the 3,004 active listings carry committed descriptions (keyed by `listing_id` and a facts hash) and paid-for embeddings. Recomputing the outlier flag before the split would change which rows are eligible for the holdout, and so the pool and order that active listings are drawn from. So `preprocess.py` still draws the holdout and active listings with the original make+model+year flag (now the internal `_selection_outlier`), then applies the fixes to market data and the holdout only (`apply_market_fixes`). Result: active listings have the same 3,004 IDs, and every column except the `is_price_outlier` label is byte-identical (checked against a pre-fix copy). All 3,004 descriptions re-merged with matching facts hashes, and the 1,000 embeddings are unchanged and still current.
- **Fix 3, outlier label per variant:** Tukey fences per make+model+variant+year when that group has **>= 8 rows**, otherwise per make+model+year with >= 5 rows, otherwise not judged. Rows without a variant always use the fallback. Quartiles exclude junk rows. 42,300 rows are judged by variant group, 14,858 by the fallback and 3,690 not at all. Flagged rows: 2,127 -> 2,561 (843 low, 1,718 high). Within one model, variants differ a lot in price (Corolla GLi vs Altis Grande), so the model-level fences flagged genuine top and base variants and missed outliers inside a variant. 8 rows is the smallest group where a quartile isn't set by one or two cars. The label changed on 65 active listings; it is never loaded into `listings`, so nothing user-facing changed.
- **Fix 4, junk rows dropped from market data** (rules approved before applying): price below 0.2x or above 5x the make+model+year median (groups >= 5; a missing or extra zero); mileage of 5+ identical digits (11111, 99999); mileage 12345 / 123456 / 1234567; more than 100,000 km per year of age. 602 clean rows match: **569 dropped from market data**, 1 from the holdout, and **32 active listings kept and reported** in `data_report.md` (they stay in active_listings and in market_data; the pricing agent excludes a listing's own ID anyway). Not applied: "under 10 km on a 2+ year-old car" (375 market rows), which overlaps the visible `is_mileage_suspect` signal (D8). Also not junk: low prices on old cars and round mileages.
- **Fix 5, one row per relisting group:** market data keeps one row per `dedup_group_id`. 831 groups collapsed, **901 rows dropped**. The active listing is kept when the group has one (36 groups). Otherwise the first row in a seeded hash order is kept, so the choice doesn't favour the higher or lower price.
- **Holdout:** 500 -> **496** (1 dropped as junk, 3 moved to market data because they are outliers under the new rule, 0 for lost comparables). Not refilled: still above the 480 floor, and refilling would mean re-drawing. Zero ID and zero dedup-group overlap with market data, and no holdout ID in any table.
- **Market data:** 60,348 -> **58,881** rows. `data/seed.py` now removes comparables that are no longer in the file (1,470 removed) on full runs; `--limit` runs only upsert.
- **Fix 7, price date:** `PRICE_DATE_YEAR = 2025` and `PRICE_BASIS = "based on 2025 market data"` in `db/config.py`; the top of `data_report.md` states the price date, and the seed's listing-date window derives from it.
- **Known gap, not changed:** `car_age` still uses `REFERENCE_YEAR = 2026`. Aligning it with the 2025 price date would change `car_age` on every active listing, which the descriptions' facts depend on, and `is_mileage_suspect` on 4 of them. It needs its own decision, with a description re-check.
- **Alternatives:** re-running the whole split with the new rules (cleaner, but it would replace active listings and orphan descriptions and embeddings); dropping the 32 junk active listings from comparables only (rejected: the instruction was to report, not change); refilling the holdout to 500 (not needed above 480).
- **Fix 6** (a harder pricing eval slice) waits for the pricing agent.

## Small fixes before the knowledge base

### D35. Car age is always PRICE_DATE_YEAR - model year; no stored age column

- **Chosen:** `db/config.py` has `car_age(year) = PRICE_DATE_YEAR - year` (a 2025 car is 0 years old). `preprocess.py` uses it for `is_mileage_suspect` and the junk rule "more than 100,000 km per year of age", and no longer writes a `car_age` column, so nothing can read a stale age. `REFERENCE_YEAR = 2026` is gone. This closes the known gap noted in D34.
- **Effect on data:** active listings keep the same 3,004 IDs and every column except `is_mileage_suspect`, which flips to false on 4 listings (2024 cars with under 1,000 km are now 1 year old, below the 2-year threshold). All 3,004 descriptions re-merged with matching facts hashes; embeddings are unaffected (the flag is not in the embedding text). The per-year mileage rule is stricter for recent cars, so 24 more junk rows leave market data: **58,881 -> 58,857** (10 of them 2024 cars). The holdout is unchanged (496, same IDs).
- **Exception, the description generator:** `generate_descriptions.py` uses age only to pick plausible seller remarks ("first owner" up to 15 years, "auction sheet available" for imports up to 6). Those remarks are part of each row's facts hash, and moving the base year to 2025 would change the hash of 300 of the 3,004 cached descriptions, so the next run would regenerate them and `--merge-only` would drop them. The generator derives age from `year` too, but with a frozen `DETAILS_AGE_BASE_YEAR = 2026`. It only affects which remark is offered, never a stated fact.
- **Explicit ages in descriptions:** a scan of `descriptions.jsonl` for stated ages ("N years old", "N saal purani/purana", "age", "umar", months) found **0**. Only 4 descriptions say "Model year 20XX", which is the row's own year. Nothing was regenerated.
- **Listing dates:** unchanged, still in the 60 days before 2025-12-31 (D33).
- **Alternatives:** keeping `car_age` but recomputing it with 2025 (a stored copy can drift again, and the instruction was to stop relying on it); moving the generator to 2025 and regenerating 300 descriptions (costs quota and changes committed test inputs for no factual gain).
- **Approved** (2026-12-03): the generator's base year stays at 2026, because it only affects which remark is offered, not any stated fact.

### D36. audit_log.risk_tier is read / write / external (migration 006)

- **Chosen:** migration 006 replaces the `risk_tier` check (`read`, `write`, `destructive`) with `read`, `write`, `external`, the gateway's tiers in CLAUDE.md. Applied migrations are never edited (D20), so it is a new migration. It rewrites no data: the gateway doesn't exist yet, so no row can hold `destructive`, and if one did the new constraint would fail and roll the migration back rather than guess a mapping.
- **Why:** `destructive` came from the marketplace design (moderators deleting listings). In the copilot the risky calls are external actions (email, calendar invites), which need approval.
- **Alternatives:** mapping `destructive` to `external` in place (no rows to map, and the meanings differ).

## Knowledge base

### D37. Car notes for 26 models; other models get market facts only

- **Chosen:** car notes for 26 models, listed in `knowledge/models.yaml`: the top 25 make+model combinations in `market_data.parquet` by listing count (58,857 rows), minus Suzuki Khyber, plus Toyota Fortuner (#27) and Hyundai Tucson (#31). Together they cover about 72% of market data.
- **Why:** Khyber's last model year is 2000, so few buyers will ask about it and there is little to source. Fortuner and Tucson are common SUV asks and were already treated as popular models when the active listings were drawn. Santro (to 2014) and Cuore (to 2012) stay. They are still frequent cheap buys, and Wikipedia-based notes are acceptable for discontinued models.
- **Thin sources:** for Japanese imports with few English sources on Pakistani ownership (Passo, Dayz, Mira, ...), the note says "No reliable source found". It never fills the gap from model memory.
- **Models without a note:** the buyer and pricing agents still get market facts for any make and model from the `market` MCP server (`get_price_stats`, `get_comparables`, `search_listings`). Only qualitative claims (strengths, weaknesses, ownership, who it suits) depend on the knowledge base. With no note, the agent says the knowledge base has nothing on that model instead of listing pros and cons (grounded-claims rule).
- **Alternatives:** strictly the top 25 (keeps Khyber, drops two SUVs buyers often ask about); top 30 (more notes to source and review, mostly low-volume models with thin sources).

### D38. Car note format: inline source IDs, computed market section, explicit gaps

- **Chosen:** one markdown file per model (`knowledge/cars/<slug>.md`) with YAML frontmatter (`make`, `model`, `years_covered`, `review_status`, and `sources` with `id`, `url`, `title`, `publisher`, `license`, `accessed`). Section headings carry no numbers (`## Strengths`, ...), so the `section` stored on each chunk is a clean name. Every claim carries an inline ID like `[S9]`. Ingestion can then attach to each chunk only the sources and licenses it actually cites, and the agent can cite the exact source.
- **Market snapshot section:** written only by `data/build_market_facts.py`, between `<!-- market-facts:begin -->` and `<!-- market-facts:end -->` markers. The script also writes `knowledge/market_facts.json`. `--check` exits 1 if a note is stale, and a test runs it. It reads only `market_data.parquet`, and only columns that are not eval labels (no `is_price_outlier`, no `dedup_group_id`, never the holdout).
  - Medians throughout. The price table shows the 15 most recent model years with at least 10 listings.
  - **Average yearly depreciation:** a weighted (sqrt n) least-squares fit of log(median price) against age, over model years aged 0-15 with at least 20 listings, needing at least 4 such years. Every price is a 2025 price, so this is the cross-sectional discount per extra year of age. Generation and variant changes are mixed in, which the note says. 3 of 26 models (Raize, Cuore, Santro) have too few qualifying years and say "not computed".
  - Mileage by age band (0-2, 3-5, 6-10, 11-15, 16-20, 21+) with the median and middle half; top 5 cities; assembly, transmission and fuel shares.
- **Source rules applied to the Corolla sample:** Wikipedia, the Toyota Indus page and named news outlets (Dawn, Profit, The News, ProPakistani), read before citing. Search-engine summaries were not trusted on their own. Dealer blogs and marketplace pages turned up by search were rejected. A claim backed by one source is marked "(single source)". Fuel economy, maintenance cost and common mechanical faults had no acceptable source, so they say "No reliable source found". One Profit claim (only imported Corollas have an "NZE" chassis prefix) was left out because Wikipedia contradicts it (the local 1.3 is the NZE170).
- **Statements about Pakistani cars in general** (e.g. "18 of 200 standards") are labelled as general, never presented as Corolla-specific.
- **Alternatives:** numbered headings as in the brief (noisier section names); one sources list per section (repetitive; inline IDs give the same per-chunk precision); the LLM writing market numbers (not reproducible, and could invent figures).

### D39. Numbers come from tools, explanations from the knowledge base (ingestion rules)

- **Chosen** (approved at checkpoint 2):
  - **Market snapshot section:** only the summary bullets are embedded (listing count, depreciation, shares, cities, mileage caveat). The price-by-year and mileage-by-age tables stay in the note for human readers but are not ingested. Agents get detailed numbers from the `market` MCP server (`get_price_stats`, `get_comparables`).
  - **Chunk size:** a section longer than about 400 tokens is split at bullet boundaries into chunks of about 300-400 tokens. A bullet is never cut in half, and every chunk keeps the "<Make Model> — <Section>:" prefix, so it reads on its own and retrieves on its own.
  - **Facelift note:** when a model's current range came out after the 2025 snapshot (e.g. the October 2026 Corolla facelift), "Variants and specs" says so, and says the snapshot listings are all pre-facelift.
  - **"Who it suits"** opens with "Summary based on the sources above.", because it is a synthesis of cited facts, not a new claim.
  - **Generated market bullets** write fuel types as CNG and LPG. They add a mileage caveat when an older age band has a lower median mileage than the band before it (possible rollover, tampering or data-entry errors).
- **Why:** numbers in embedded text go stale and compete with the live tool answers. A retrieved table row with no context is easy to misquote. Tools give exact, filterable figures, and the knowledge base explains them. Smaller, self-contained chunks retrieve more precisely than whole long sections.
- **Alternatives:** embedding whole sections including tables (larger, noisier chunks, numbers duplicated with tools); fixed-size token windows (would cut bullets and citations apart).

### D40. Licensing: code MIT, knowledge base CC BY-SA 4.0

- **Chosen:** `LICENSE` (MIT) for the code, and `knowledge/LICENSE` (the CC BY-SA 4.0 legal text) for `knowledge/`, because the car notes adapt Wikipedia content and ShareAlike applies to adaptations. The README states both. `knowledge/SOURCES.md` is now generated by `data/build_sources.py` from each document's frontmatter, and a test fails if it is stale.
- **Alternatives:** CC BY-SA for the whole repo (wrong for code); keeping Wikipedia facts out of the notes (loses the best license-friendly source).


### D41. Wikipedia sentences that cite PakWheels count as PakWheels content

- **Problem:** some Wikipedia sentences about Pakistan rest only on PakWheels blog references. Citing Wikipedia for those facts would launder PakWheels content through a license-friendly source. Examples: the Swift and Mehran end dates, the Bolan variant list, and the October 2026 Corolla facelift.
- **Chosen:**
  - Before a Wikipedia fact goes into a note, check the reference behind that sentence in the raw wikitext.
  - If the only reference is pakwheels.com, treat the sentence as PakWheels content. Either find an independent source (news, manufacturer, government) or write "No reliable source found".
  - Notes in batches 1-3 were audited this way. The affected claims were re-sourced or removed: City, Civic, Cultus, Alto, Mehran, Wagon R, Swift, Bolan and Corolla.
  - Two more groups of news pieces are excluded: those written by PakWheels staff (e.g. Dawn 1343601 and 1299599, by a PakWheels writer; 1299599 was also sponsored), and sponsored posts (e.g. a sponsored ProPakistani Hilux page).
- **Open point (resolved in D43):** the October 2026 Corolla facelift was first sourced only to a Daily Pakistan report (6 October 2026). It is now also cited to ProPakistani's launch-price report (14 October 2026) and the Toyota Indus Corolla page.
- **Alternatives:** trust Wikipedia as a whole (simpler, but breaks the no-PakWheels rule in substance); drop Wikipedia for Pakistan-specific facts entirely (loses many well-sourced facts that cite manufacturer pages or newspapers).

### D42. Scam-patterns guide: sourcing and unsourced guidance

- **Chosen:**
  - Each SP section follows a fixed template: Description, Red-flag signals, Example ad phrases (English and Roman Urdu), Legitimate look-alikes, How a buyer can verify, Severity. A test checks the order, the fields and the citations.
  - **Sources:** Pakistani official guidance where it could be read, mostly through news coverage of it: the NCCIA online-shopping advisory, FIA and State Bank warnings, CPLC, and the Punjab Excise department. FIA car-fraud cases reported by Pakistani newspapers. FBI IC3 and US FTC guidance, which are US government works, for patterns with no Pakistani source.
  - **Not sourced:** example phrases (our own writing), look-alikes and severity levels (Mandi AI's guidance for weighing signals). The guide states this at the top. Any other uncited check or signal is marked *(our guidance)* instead of being passed off as sourced.
  - **Excluded:** a Tribune story on an FIA bank-fraud network (not about cars), and the NTISB advisory PDF (could not be read as text, and it links to a suspicious third-party domain).
- **Pages that could not be read:** the NCCIA advisories page, the SBP warnings index, Sindh and Islamabad Excise sites, Scamwatch, NHTSA's odometer page, gov.uk and the FTC private-seller page. Facts from them are not cited. The NCCIA helpline 1799 rests on one news report and is marked "(single source)".
- **Alternatives:** citing only Pakistani sources (would leave copied photos and payment methods unsourced); writing practical checks without marking them (simpler, but breaks the "every claim has a source" rule).

### D43. Checkpoint-2 answers: dated sources, attribution, disagreements

- **Chosen** (approved by the user after the scam guide was drafted):
  - **Dated sources are acceptable.** Recent ones are preferred when available. Every source in the frontmatter now has a `published` date (null for undated pages such as Wikipedia and official product pages). Ingestion copies it into each chunk's metadata, so agents can say "as reported in <year>".
  - **"Who it suits"** stays, opening with "Summary based on the sources above."
  - **Official advisories read through the news:** when the official page won't load, cite reputable news coverage, attributed in the text as "<agency> advisory, as reported by <outlet> (<date>)". Pakistani sources are preferred. Foreign sources (FBI IC3, US FTC) are labelled "general (US)" in the text and carry `scope: general (US guidance)` in the frontmatter.
  - **SP-11, SP-12 and the legitimate look-alikes stay** in the scam guide.
  - **Disagreements are stated, not resolved:** where sources differ, the note says "sources differ: X reports A, Y reports B" instead of picking one. Applied to Swift (start month), Prado (petrol engine size), Cuore (end month), Hilux (launch date), Santro (end year) and Fortuner (diesel variant name).
  - **Prado:** the 2.8 figure is the diesel (1GD-FTV) in both sources. They differ only on the petrol: Wikipedia, citing Toyota Indus, gives a 2.7-litre 2TR-FE, while ProPakistani's launch report labels the petrol "2.8L" too.
  - **Hilux:** Wikipedia's "early 2017" sentence cites a February 2017 ProPakistani report. The note had wrongly called it uncited; this is corrected.
  - **Corolla facelift:** cited to ProPakistani (14 October 2026; introductory ex-factory prices Rs 6.099-7.749 million for cars invoiced 16 October to 31 December 2026) and the Toyota Indus Corolla page, which lists the refreshed range including a 1.6 CVT-i Special Edition. It is no longer described as unannounced.
- **Alternatives:** picking the most authoritative source in each disagreement (hides real uncertainty from agents and users); dropping undated official pages (loses manufacturer specs).

### D44. Knowledge-base ingestion and hybrid search

- **Chosen:**
  - **`rag/ingest_knowledge.py`** chunks the car notes and the scam guide as agreed in D39.
    - One chunk per `##` section. A section over ~400 tokens (estimated at 4 characters a token) is split at bullet boundaries into balanced chunks. A lead-in line ending in ":" stays with the lines it introduces.
    - Each chunk starts "<Make Model> — <Section>:", or "SP-<n> <title> — <parts>:" in the scam guide. The Sources section is not embedded.
    - Market snapshot: only the generated summary bullets.
    - **Other tables** (variant and price tables) become one bullet per row ("Variant: 2.7 G; Price: Rs 14,929,000"). This keeps the facts without embedding markdown tables.
    - **Scam guide:** the template parts of each SP section are packed into body chunks, and the look-alikes part is always a separate chunk (`chunk_kind = 'lookalike'`, id `scam/SP-<n>#lookalike`). This lets the ad checker retrieve the "honest explanation" for a signal on its own.
  - **Metadata** (migration 007): `sp_id`, `chunk_kind`, `chunk_index`, `review_status`, `content_hash`, `ingested_at`, and `sources`. `sources` is a JSON list of only the sources the chunk cites through its [S#] tags, each with url, title, publisher, published date, accessed date, license and, for foreign sources, `scope`. The `license` column holds the knowledge base's own license (CC BY-SA 4.0).
  - **Embeddings** reuse `data/embed.py`: the same model, dimension, "title: ... | text: ..." input, hash scheme, quota handling and local cache as the listings. A changed chunk loses its stale vector on upsert and is re-embedded. Unchanged chunks are never re-embedded. When the daily quota runs out, the script stops with exit code 2, and the next run continues.
  - **`rag/search_knowledge.py`** does hybrid search. Vector search (cosine, HNSW) and full-text search are fused with reciprocal rank fusion (k = 60). Optional filters are make, model, source_type, sp_id and chunk_kind.
    - Full-text keeps the `simple` configuration (D23). The query becomes an OR of its non-stopword terms with prefix matching, with a trailing plural "s" removed.
    - Ranking uses `ts_rank_cd` with length normalisation (flag 1). Without it, long chunks that repeat one word (e.g. "accident" in the import notes) tied at the top and buried short, focused chunks such as look-alikes.
    - Query vectors go into the same local cache. Without an embedding (no key, or the quota is used up), search falls back to full-text only.
- **Alternatives:** fixed-size token windows (cut bullets and citations apart); storing every source of the document on every chunk (agents would cite sources the chunk doesn't support); the `english` text-search configuration (rejected in D23 for Roman Urdu); a separate reranker now (planned for the buyer agent's listing search; not needed for 214 chunks yet).

### D45. Read-only database role for the market and knowledge MCP servers

- **Chosen:** migration 008 creates `mandi_readonly`, a login role with SELECT on `listings`, `market_comparables` and `knowledge_chunks` only, granted **column by column**.
  - `market_comparables.is_price_outlier` is not granted, so the no-leakage rule is enforced by Postgres itself. Any SQL the market server runs, buggy or not, gets "permission denied" if it touches the label, including `SELECT *`. `dedup_group_id` is in no table; if a later migration adds it, the role still can't read it, because new columns are never granted implicitly.
  - The role has no access to `users`, `saved_reports`, `audit_log` or `pending_approvals`, and `default_transaction_read_only = on` makes every transaction read-only.
  - `REVOKE CREATE ON SCHEMA public FROM PUBLIC`: `migrate.py --reset` recreates `public` with ALL for PUBLIC, which would let the role create tables.
  - Roles are cluster-wide, so `--reset` keeps the role; creation is guarded by `IF NOT EXISTS` and the grants are re-applied on every migrate.
  - The password (`mandi_readonly`) is a local-development default, like `mandi`/`mandi` in docker-compose; servers read `READONLY_DATABASE_URL`. Outside local development, change it with `ALTER ROLE`.
  - The MCP server tests connect as this role against a test schema with the same column grants, so a tool that reads a label fails its test.
- **Alternatives:** a view per table without the label columns (works, but the base tables stay readable to the same connection); filtering in application code only (one forgotten column list leaks the label); one database user for everything (simplest, but nothing stops a read tool from reading labels or writing).

### D46. MCP servers: SDK version, tool shapes, preferences storage

- **Chosen:**
  - **SDK:** the official MCP Python SDK, pinned `mcp>=1.24,<2`, using `FastMCP`. mcp 2.x renamed FastMCP to `MCPServer`, and `langchain-mcp-adapters` (needed for the agents in Phase 2) still requires `mcp<2`. stdio transport only.
  - **Three servers** in `mcp_servers/{market,knowledge,users}/server.py`. One short-lived database connection per tool call: simple, and fast enough locally. Read tools are annotated `readOnlyHint=true`, write tools `readOnlyHint=false`.
  - **Errors:** expected problems raise `ToolError` with one plain sentence ("No user with id 7."). Anything else is logged to stderr with its traceback and returned as a one-line "Internal error (<type>)". stdout is reserved for the protocol, so the embedder's retry messages are redirected to stderr.
  - **market:** every response has `data_as_of: "2025 market snapshot"`. `search_listings` uses SQL filters plus optional keyword full-text (`plainto_tsquery`); no vector search yet. Results never include the synthetic description. `get_comparables` widens until it has 5 matches: model year ±1, then ±2, then without the city, and returns the steps it applied. Transmission is never relaxed.
  - **knowledge:** search reuses `rag/search_knowledge.py`. It runs text-only, and says so in `search_mode`, when no chunk has an embedding or the query can't be embedded. Sources are cut down to id, title, publisher and date. `search_scam_patterns` adds the "Legitimate look-alikes" chunk of every matched pattern, so the ad checker always sees the honest explanation next to the red flag.
  - **Preferences** are stored in a new `users.preferences` jsonb column (migration 009), validated by a typed `Preferences` model (budget, cities, makes, models, body types, transmission, fuel, year, mileage, notes; extra keys rejected). `save_preferences` merges: fields not passed keep their value. `get_preferences` never returns the user's name or email.
  - The users server connects as the owner role for now. A narrower write role belongs with the policy gateway (Phase 4).
- **Alternatives:** mcp 2.x (would block `langchain-mcp-adapters`); a separate `user_preferences` table (one more table for one JSON value per user); free-form preference dicts (the model could store anything, including personal data); a long-lived connection pool (not needed at this scale).

### D47. Pricing agent skeleton: a fixed graph, numbers in code, MCP over stdio

- **Chosen:**
  - **A fixed LangGraph graph, not a tool-calling (ReAct) agent.** Six nodes: `parse_specs` → `check_missing` → `fetch_comparables` → `compute_range` → `write_report` → `save_report`. Pricing always takes the same steps, so letting the LLM choose tools would add cost and failure modes without adding ability. Two conditional edges: `check_missing` loops back to `parse_specs` after asking the user, and `fetch_comparables` skips `compute_range` when there are no comparables.
  - **Missing fields use `interrupt()`.** `check_missing` asks for make, model, year or mileage, appends the answer to `user_input`, and the graph parses the whole text again. Turning words into specs stays in one node.
  - **Every `CarSpecs` field is nullable.** A required `year: int` in the structured-output schema forces the LLM to invent a year. "Required" is enforced by `check_missing` instead.
  - **Numbers come from code; the LLM only explains.** `compute_price_range` is pure Python (no LLM, no ML). `write_report` renders the range, confidence, relaxations and comparables itself. The LLM writes only the "why this price" paragraph, from a JSON payload, and its prompt forbids new or recalculated numbers. That rule is also checked in code: if the paragraph contains any number not in the payload (`ungrounded_numbers`), it is replaced with a fixed sentence and a warning is logged. Formatting such as "75,600" for 75600 passes the check; rounding such as "44 lakh" for 43.95 does not.
  - **The user id comes from the run config** (`configurable.user_id`), not the state: it is who is asking, not part of the car.
  - **MCP access goes through `langchain-mcp-adapters`.** `MultiServerMCPClient` uses stdio and one short-lived server process per call (about 1-2 s locally). Tool lists are cached. `handle_tool_errors=False` makes failures raise `MCPToolError`. `call_tool` is where the policy gateway goes in Phase 4. Servers started by agents log at `MANDI_MCP_LOG_LEVEL` (default WARNING).
  - **Checkpointer:** `MemorySaver` for now, with an explicit msgpack allowlist (`CarSpecs`, `PriceRange`). LangGraph will refuse to deserialise unlisted types from checkpoints. Postgres checkpointer with the supervisor.
  - **Saving is best effort.** If `save_report` fails, the user still gets the report (`report_id=None`, warning logged).
  - **No temperature setting.** Gemini 3.x models use fixed sampling and ignore it. Requests are spaced to `MANDI_LLM_RPM` with LangChain's `InMemoryRateLimiter`.
  - **Teaching split:** `parse_specs`, `fetch_comparables` and `compute_price_range` are hand-written by the project owner. Their tests (`tests/test_parse_specs.py`, `test_fetch_comparables.py`, `test_compute_range.py`) fail until each function exists. They were checked against a throwaway reference implementation that is not in the repo. `tests/test_graph.py` runs the whole graph with fakes for those three. Real-API tests are marked `integration` and run only with `-m integration`.
  - **Quick check:** `evals/pricing_quick_check.py` runs the full agent on 10 holdout cars (seed 42) from a text description without the price. It compares the agent's range and mid price with a baseline: the median price of the same make, model and year in `market_comparables`, queried directly so the baseline doesn't depend on the system under test.
- **Open:** `get_comparables` returns at most 10 rows, so the suggested "≥ 15 comparables = high confidence" rule can't fire yet. This is decided when `compute_price_range` is written. The tool also doesn't filter by variant (an Oriel can be compared with a Turbo).
- **Alternatives:** a ReAct agent with the market tools bound (non-deterministic and harder to test for a fixed flow); the LLM producing the price range (hallucinated numbers; against the no-ML, grounded design); parsing the user's answer inside `check_missing` (two places that parse specs); persistent MCP sessions (faster, but premature for a CLI); the user id in state (mixes who is asking with what is being priced).

### D48. get_comparables matches longer model names to a known model

- **Problem:** the market tool matched model names exactly, but the LLM's split between model and variant varies from run to run. In the pricing quick check, a "2018 Toyota Hilux Revo V Automatic 2.8" got `model="Hilux Revo"` once and `model="Hilux"` on a re-run. The first found 0 comparables, although the data has 14.
- **Chosen:** inside `get_comparables`, before searching, the given model is resolved against the make's known model names (`match_model` in `mcp_servers/market/server.py`):
  - An exact match (any case) always wins. The data has many names where a longer one is a different car ("Corolla" / "Corolla Cross", "Pajero" / "Pajero Mini", "Alto" / "Alto Lapin"), so a name that exists is never shortened.
  - Otherwise the longest known name the given one starts with, as whole words: "Hilux Revo" → "Hilux", "Corolla Cross HEV Z" → "Corolla Cross HEV". "Corollas" matches nothing.
  - The match is reported as the first `widening_steps` entry ("matched model 'Hilux Revo' as 'Hilux'"). It shows in the report and lowers confidence one level, like any widening, because a guessed match can be wrong (an unlisted "Corolla Spacio" would map to "Corolla").
- **Not handled:** names shorter than the data's ("Yaris" when the data has "Yaris Sedan" and "Yaris Hatchback" is ambiguous) and spelling variants ("WagonR"). These still return 0 comparables with a note.
- **Alternatives:** a prompt example in `parse_specs` (fixes only the cases thought of, and only for one caller); giving the LLM the list of canonical model names (most precise, but needs a new tool or resource and a long prompt; worth revisiting if the cases above show up in evals); fuzzy string matching (similar-looking names such as "Corolla" and "Corolla Cross" are different cars, and fuzzy scores can't tell a trim from a different model).

### D49. get_comparables filters by variant, and drops that filter last

- **Problem:** comparables ignored the variant, which is one of the biggest price factors. For a 2018 automatic Corolla in Lahore, Altis Grande comparables have a median of 54.25 lakh; without the variant filter (GLi, Altis and Grande mixed) the median is 48.9.
- **Chosen:**
  - `get_comparables` takes an optional `variant`, and `fetch_comparables` passes `specs.variant`.
  - **Whole-word matching:** a listing matches when every word of the given variant is in its variant (`string_to_array(lower(variant), ' ') @> words`). Variant strings in the data mix trim, transmission and engine ("GLi 1.3 VVTi", "GLi Automatic 1.3 VVTi"), so exact string matching would rarely hit. "GLi" matches both; "Li" matches neither.
  - **Dropped last:** exact → year ±1 → ±2 → no city → no variant. A different trim moves the price more than a model year or the city. After the filter is dropped, matching variants still sort first.
  - **Unknown variant:** if no listing of the model has the variant (any year), the filter is skipped from the start, reported as "no listings with variant 'X'; compared all variants", and confidence drops one level.
- **Measured so far:** on the 3 quick-check cars the agent's error went from 1.8 to 3.5 lakh. Looking at the comparables: one car was unchanged (no variant data), one moved from a mix including cheaper VXRs to VXLs only (correct trim, further from this cheap car), and one exposed a separate problem: with a ±1 year window, the median mixes model years without adjusting for age, so a sample with more newer cars prices too high. Three cars can't decide this; the full holdout run with and without the variant filter will.
- **Known limits:** loose at the base-trim level ("Altis" also matches "Altis Grande"; "VTi" also matches "VTi Oriel"). 12% of market rows have no variant and never match the filter.
- **Alternatives:** exact variant match (rarely hits given the spelling mix); variant as a sort key only, never a filter (silently mixes trims whenever the right trim is scarce); dropping the variant before the year (a different trim usually moves the price more than one model year).

### D50. Pricing holdout eval without the LLM; first full results

- **Chosen:** `evals/pricing_holdout.py` prices all 496 holdout cars with the real `fetch_comparables` node and `compute_price_range`, with specs built from each row. No Gemini calls, so parsing errors can't mix into the pricing score and a full run takes about 95 s at no quota. The market tool is called in-process instead of over MCP stdio: same function, same read-only role. Configs are (name, specs-builder) pairs, so an experiment is one more entry. Baseline: median of the same make + model + year in `market_comparables`. Headline metric is MAPE, because MAE is dominated by expensive cars. Wins and losses against the baseline count differences of 10,000 PKR or less as ties.
- **Results (4 December 2026, all 496 cars):**

  | | MAPE | median APE | in range | wins / losses vs baseline |
  |---|---|---|---|---|
  | with variant (D49) | 8.2% | 5.8% | 44.8% | 48.2% / 36.8% |
  | without variant | 8.5% | 6.0% | 45.0% | 48.6% / 38.8% |
  | baseline | 9.9% | 6.9% | | |

  - The agent beats the baseline: about 17% lower MAPE, and closer on 254 cars against 203. The margin is real but modest: the method is a refined median.
  - The variant filter helps a little (8.5% → 8.2%). The worse 3-car quick check in D49 was noise.
  - Confidence tracks error: medium 5.9% MAPE, low 9.6%. "High" never fires (10-row limit). 63% of cars are "low".
  - Hardest slices: old cars (15+ years, 11.4%) and imported cars (9.1%, no better than baseline on wins/losses). Rare models: 21 cars, too few to read.
  - Cars whose search widened the model year have higher error (9.6% vs 5.9%). That is partly because rarer cars need widening, but it supports trying a year adjustment next.
  - The 25th-75th percentile range contains 45% of real prices, as designed. A range shown to users probably wants to be wider.
- **Alternatives:** running the full graph with Gemini (about 1,000 calls, mixes parsing errors into the pricing score); calling the MCP server over stdio (one process per call, about 100x slower, same results).

### D51. Buyer agent: a fixed graph with intent routing, evidence ids and a deterministic verifier

- **Chosen:** `agents/buyer/` is a LangGraph graph, like the pricing agent, not a ReAct loop with tools bound to the LLM.
  - **Flow:** `start_turn → load_preferences → parse_request → check_missing →` one branch per intent (`shortlist_models` for recommend, `find_listings`, `compare_models`, or straight on for a question) `→ gather_evidence → compose_answer → verify_grounding →` finish, or a retry, or a strip step `→ update_preferences`. `route_by_intent` is a plain router wired with `add_conditional_edges`. `route_after_check` calls it after handling two special cases: re-parsing after a budget question, and giving up on a recommendation with no budget.
  - **Multi-turn:** one thread per chat. The checkpointer keeps `messages` (with the `add_messages` reducer), `preferences` and the last `request`. `start_turn` moves the last request to `previous_request` and resets the per-turn keys (evidence, draft, verification, retries). Follow-ups like "only automatics" are parsed against `previous_request`.
  - **Missing budget:** only `recommend` and `find_listings` need one. The saved budget is used if there is one. Otherwise `interrupt()` asks, at most twice. The answer becomes a new `HumanMessage`, and the half-finished request becomes `previous_request`, so `parse_request` handles "35 lakh" as an ordinary follow-up. Words are turned into a request in one place only.
  - **Evidence ids:** stats `M1..`, listings `L1..`, knowledge chunks `K1..`, assigned in a fixed order so the same tool results give the same ids. A chunk fetched for two priorities gets one id. The notes' own `[S3]` markers are removed from chunk text, because the answer must cite evidence ids, not a note's internal numbering. The LLM never sees source lists. `finish` renders `[K3]` as numbered footnotes with title, publisher and date, removes `[M1]`/`[L2]` and adds one "2025 market snapshot, not live ads" line.
  - **Verifier (no LLM):** (1) every number in the answer appears in the evidence, the request or the user's message, also as lakh / crore / million / PKR (47.5 lakh = 4,750,000). Rounding is not allowed (47.53 → 47.5 fails), as in the pricing report. (2) Every cited id exists. (3) Every recommended model is within budget by its median or at least one listing. (4) Every "factual" sentence has a citation. Up to 2 re-drafts with the issues as feedback, then the failing sentences (and over-budget models) are removed and a note says so.
  - **Memory:** `load_preferences` reads `users.get_preferences` once per thread. `update_preferences` saves only changed durable fields (budget, city, transmission, body type, priorities), only from recommend and find_listings, and logs every save (logger `mandi.buyer.memory`). `Preferences` gained a `priorities` field; no migration was needed because the column is jsonb.
- **Teaching split:** `parse_request`, `route_by_intent` and the market tool `get_affordable_models` (D52) are written by the project owner. Their tests fail until then. `tests/test_buyer_graph.py` runs every path with fakes for those parts.
- **Known limits:**
  - The "factual sentence" test is a heuristic: it treats a sentence as a claim if it names a model or uses a claim word. It misses claims without either ("It's a great first car") and flags harmless sentences that use a claim word ("You said fuel economy matters"). Citation coverage built on it is approximate.
  - The number check accepts any number that appears anywhere in the evidence, so a number copied into the wrong place still passes.
  - The shortlist's priority boost counts which notes come up in a knowledge search for the priority, skipping chunks that say "No reliable source found". It is a tie-breaker, not a judgement of which car is better.
  - `find_listings` uses SQL filters only and sorts cheapest first. Hybrid listing search (pgvector + full text + RRF + reranking) is still Phase 3 work. Plain questions skip listings.
  - Each MCP call starts a server process, so a turn takes about 10-15 s of tool time even with calls run concurrently (at most 6 at once).
- **Alternatives:** a ReAct agent choosing tools (harder to test, and grounding would rest on the prompt alone); an LLM judge as the verifier (costly, non-deterministic, and it can be argued with; it belongs in the eval, not the loop); passing the whole chat history to the parser (longer prompts, and older turns would compete with `previous_request`); saving preferences on every request (questions would rewrite the profile).

### D52. get_affordable_models; buyer filters on search_listings; shared agent code; tool registry

- **`get_affordable_models`** (market server, read tier): for each make + model, the newest model year whose median asking price is within the budget (and at least `budget_min_pkr`), ignoring model years with fewer than 5 listings. Row filters (city, transmission, body type, fuel, max mileage) apply before grouping. Sorted by listing count, then make and model. `has_knowledge_note` comes from `knowledge_chunks`, which the read-only role can already read. It answers "what can 35 lakh buy?" in one query instead of one `get_price_stats` call per model. Written by the project owner; `tests/test_affordable_models.py` defines the contract and was checked against a throwaway reference implementation that is not in the repo.
- **`search_listings`** gained `price_min`, `body_type`, `fuel` and `mileage_max`, and its rows now include make, model, variant, fuel and body type, so the buyer agent can group listings by model. Still no description: those are synthetic.
- **`agents/common/`** now holds `mcp_client.py` and `llm.py`, shared by the pricing and buyer agents (moved from `agents/pricing/`; imports updated, no shims).
- **`gateway/tool_registry.yaml`** lists every MCP tool with its risk tier (read / write / external, D36). `tests/test_tool_registry.py` checks that it matches the servers' tools and their read-only annotations, so a new tool can't be added without a tier. Per-agent allowlists (`policies.yaml`) come with the gateway in Phase 4.
- **Alternatives:** computing affordability in the agent from `get_price_stats` per model (dozens of calls, and the agent would need the list of models); a materialized view of medians per model year (faster, but one more thing to refresh, for a table that never changes).

## CI

### D53. GitHub Actions runs the pytest suite on every push and pull request

- **Chosen:** `.github/workflows/ci.yml` runs `tests/` on every push (any branch) and on every pull request into `main`. It uses Ubuntu, Python 3.12 and a `pgvector/pgvector:pg16` service (the docker-compose image), applies every migration, then runs pytest. A newer push cancels the older run on the same branch or PR.
  - **Runs for real:** the MCP server, knowledge-ingest, read-only-role, graph, verifier and unit tests. The database tests build their own fixture rows, so CI needs no seed.
  - **Skips by design:** tests that need `data/processed/*.parquet` or `data/raw/` (not in git, D1), the seeded-database count checks, and `integration` tests (real Gemini). CI needs no secrets and uses no quota. The data pipeline is therefore tested locally only.
  - `tests/test_preprocess.py` used to rebuild the parquet files from the raw CSV when they were missing, which errors on a fresh checkout. It now skips when the raw file is missing too, like the other data tests.
  - **Stub tests excluded:** `test_affordable_models.py`, `test_parse_request.py` and `test_route_by_intent.py` test functions the project owner hasn't written yet (D51, D52). The workflow `--ignore`s them, one line each, to be deleted as each function lands. Otherwise every run would be red and real regressions would hide in the noise.
  - **Checked before committing:** the workflow's steps were run in a `python:3.12` container on a clean `git archive` of the repo against a fresh pgvector database: 226 passed, 58 skipped, 0 failed.
- **Alternatives:** committing the processed data so the data tests run in CI (breaks the no-redistribution rule); a Gemini key as a CI secret for the integration tests (quota on every push; better as a nightly job with the full evals, Phase 5); running the stub tests and accepting red runs until they're written; a Python 3.11 + 3.12 matrix (doubles the run time for little gain at this stage).
