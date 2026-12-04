# Mandi AI - common tasks. Typical first run:
#   make up db-reset seed embed test
# Quick run on a subset:  make db-reset seed LIMIT=200
# (No make on Windows? Run the python commands below directly.)

PYTHON ?= python
LIMIT  ?=
LIMIT_FLAG := $(if $(LIMIT),--limit $(LIMIT),)

.PHONY: up down migrate db-reset seed embed ingest test test-fast pricing-check buyer buyer-check

up:            ## start Postgres (pgvector) and Redis
	docker compose up -d --wait

down:          ## stop containers (data volumes are kept)
	docker compose down

migrate:       ## apply pending SQL migrations
	$(PYTHON) db/migrate.py

db-reset:      ## drop every table and re-run all migrations
	$(PYTHON) db/migrate.py --reset

seed:          ## load demo users, snapshot listings and market comparables (no embeddings)
	$(PYTHON) data/seed.py --skip-embeddings $(LIMIT_FLAG)

embed:         ## embed new or changed listings with Gemini
	$(PYTHON) data/embed.py $(LIMIT_FLAG)

ingest:        ## chunk the knowledge base, upsert it and embed new or changed chunks
	$(PYTHON) rag/ingest_knowledge.py $(LIMIT_FLAG)

test:          ## full pytest suite (DB tests skip if Postgres is not reachable)
	$(PYTHON) -m pytest tests -q

test-fast:     ## offline tests: no database, no API calls
	$(PYTHON) -m pytest tests/test_seed.py tests/test_generate_descriptions.py tests/test_market_facts.py \
		tests/test_graph.py tests/test_compute_range.py tests/test_parse_specs.py \
		tests/test_fetch_comparables.py tests/test_buyer_graph.py tests/test_buyer_nodes.py 		tests/test_verify_grounding.py tests/test_tool_registry.py -q

pricing-check: ## pricing agent on 10 holdout cars vs the median baseline (20 Gemini requests)
	$(PYTHON) evals/pricing_quick_check.py $(LIMIT_FLAG)

buyer:         ## chat with the buyer agent (demo user 1; -v logs every node)
	$(PYTHON) -m agents.buyer.cli

buyer-check:   ## buyer agent on evals/datasets/buyer_requests.jsonl (2-4 Gemini requests each)
	$(PYTHON) evals/buyer_quick_check.py $(LIMIT_FLAG)
