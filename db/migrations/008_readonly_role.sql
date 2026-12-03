-- Read-only role for the market and knowledge MCP servers (decision D45).
--
-- Column-level grants: the role can SELECT only the columns listed here. Eval labels stay
-- unreadable at the database level, whatever SQL a server runs:
--   - market_comparables.is_price_outlier is left out.
--   - dedup_group_id exists in no table (it stays in the parquet files); if a later migration
--     adds it, the role still can't read it, because new columns are never granted implicitly.
-- `SELECT *` on market_comparables fails for this role, so servers name their columns.
--
-- Roles belong to the whole Postgres cluster, not the schema, so `migrate.py --reset` keeps
-- the role; the grants are re-applied when this migration runs again.
-- The password is a local-development default, like mandi/mandi in docker-compose.yml.
-- Outside local development, change it: ALTER ROLE mandi_readonly PASSWORD '...';

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mandi_readonly') THEN
        CREATE ROLE mandi_readonly LOGIN PASSWORD 'mandi_readonly';
    END IF;
END
$$;

-- Belt and braces: every transaction this role opens is read-only.
ALTER ROLE mandi_readonly SET default_transaction_read_only = on;

-- migrate.py --reset recreates `public` with ALL granted to PUBLIC, which includes CREATE.
-- Take CREATE back so the read-only role can't create tables either.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO mandi_readonly;

GRANT SELECT (id, title, description, description_source, make, model, variant, year,
              mileage_km, engine_cc, battery_kwh, fuel, transmission, assembly, body_type,
              color_raw, color_base, features, registered_in, city, price_pkr,
              is_mileage_suspect, listed_at, embedding, embedding_model, embedding_hash,
              embedded_at, search_tsv)
    ON listings TO mandi_readonly;

-- Every column except is_price_outlier.
GRANT SELECT (id, make, model, variant, year, mileage_km, engine_cc, battery_kwh, fuel,
              transmission, assembly, body_type, color_base, features, registered_in, city,
              price_pkr, is_mileage_suspect)
    ON market_comparables TO mandi_readonly;

GRANT SELECT (id, doc_id, source_type, make, model, section, content, source, license,
              embedding, embedding_model, embedding_hash, embedded_at, search_tsv, sp_id,
              chunk_kind, chunk_index, review_status, sources, content_hash, ingested_at)
    ON knowledge_chunks TO mandi_readonly;
