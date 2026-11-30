-- listings: structured filters, full-text and vector search
CREATE INDEX listings_make_model_year_idx ON listings (make, model, year);
CREATE INDEX listings_city_idx            ON listings (city);
CREATE INDEX listings_price_idx           ON listings (price_pkr);
CREATE INDEX listings_status_idx          ON listings (status);
CREATE INDEX listings_seller_idx          ON listings (seller_id);
CREATE INDEX listings_search_tsv_idx      ON listings USING gin (search_tsv);
CREATE INDEX listings_embedding_idx       ON listings USING hnsw (embedding vector_cosine_ops);

-- market_comparables: comparable lookups by model/year, city and price
CREATE INDEX market_make_model_year_idx ON market_comparables (make, model, year);
CREATE INDEX market_city_idx            ON market_comparables (city);
CREATE INDEX market_price_idx           ON market_comparables (price_pkr);

CREATE INDEX listing_photos_listing_idx ON listing_photos (listing_id, position);
CREATE INDEX messages_listing_idx       ON messages (listing_id, created_at);
CREATE INDEX messages_recipient_idx     ON messages (recipient_id, created_at);
CREATE INDEX messages_sender_idx        ON messages (sender_id, created_at);
CREATE INDEX reports_listing_idx        ON reports (listing_id);
CREATE INDEX reports_open_idx           ON reports (created_at) WHERE status = 'open';
CREATE INDEX audit_log_created_idx      ON audit_log (created_at);
CREATE INDEX audit_log_agent_idx        ON audit_log (agent, created_at);
CREATE INDEX pending_approvals_open_idx ON pending_approvals (requested_at) WHERE status = 'pending';
