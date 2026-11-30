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

### D11. Price outliers flagged, not dropped, and kept away from agents

- **Chosen:** per make+model+year group with >= 5 rows, rows outside 1.5 x IQR get `is_price_outlier` (2,127 rows). The flag is kept in the data files and in `market_comparables`. It is not on `listings`, and no MCP tool returns it to an agent.
- **Why:** the trust & safety agent must detect underpriced cars from comparables itself; giving it the label would make its eval meaningless. Whether the `market` MCP server may use the flag internally (e.g. to drop outliers from comparables without returning it) is decided when that server is built.
- **Alternatives:** dropping outliers (removes real market variance and the scam-detection signal); flagging only low outliers.

### D12. Pricing holdout: 500 rows, stratified, with guaranteed comparables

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
