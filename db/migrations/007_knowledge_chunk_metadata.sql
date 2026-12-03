-- Metadata for knowledge-base ingestion (rag/ingest_knowledge.py, decision D44).
-- search_tsv (migration 005) is a generated column, so ingestion never writes it.

ALTER TABLE knowledge_chunks
    ADD COLUMN sp_id         text,                                   -- 'SP-1' ... for the scam guide
    ADD COLUMN chunk_kind    text  NOT NULL DEFAULT 'body'
                                   CHECK (chunk_kind IN ('body', 'lookalike')),
    ADD COLUMN chunk_index   int   NOT NULL DEFAULT 1,               -- order within the section
    ADD COLUMN review_status text  NOT NULL DEFAULT 'draft'
                                   CHECK (review_status IN ('draft', 'reviewed')),
    -- Only the sources this chunk cites ([S#] tags): [{id, url, title, publisher, published,
    -- accessed, license, scope?}]. published is null for undated pages (e.g. Wikipedia).
    ADD COLUMN sources       jsonb NOT NULL DEFAULT '[]',
    ADD COLUMN content_hash  text,                                   -- hash of content + metadata
    ADD COLUMN ingested_at   timestamptz,
    ADD CONSTRAINT knowledge_chunks_scam_has_sp_id
        CHECK (source_type <> 'scam_guide' OR sp_id IS NOT NULL),
    ADD CONSTRAINT knowledge_chunks_lookalike_is_scam
        CHECK (chunk_kind <> 'lookalike' OR source_type = 'scam_guide');

CREATE INDEX knowledge_chunks_sp_idx ON knowledge_chunks (source_type, sp_id);
