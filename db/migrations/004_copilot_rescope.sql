-- Copilot rescope (decision D33): drop the marketplace-only parts.
--
-- Mandi AI no longer hosts listings, so there are no sellers, messages, seller reports,
-- photos or moderators. `listings` becomes a read-only 2025 snapshot.
--
-- This migration only ALTERs `listings`: the table and its embedding columns are kept,
-- so existing embeddings survive. Seed data in `users` is deleted; data/seed.py inserts
-- the demo users afterwards.

-- 1. Marketplace-only tables.
DROP TABLE messages;
DROP TABLE reports;          -- buyer reports against sellers (not the copilot's saved reports)
DROP TABLE listing_photos;

-- 2. listings: no seller accounts and no lifecycle; every snapshot listing is complete.
ALTER TABLE listings DROP CONSTRAINT listings_check;          -- "status = 'draft' OR core facts"
ALTER TABLE listings DROP CONSTRAINT listings_seller_id_fkey;
DROP INDEX listings_status_idx;
DROP INDEX listings_seller_idx;
ALTER TABLE listings DROP COLUMN seller_id;
ALTER TABLE listings DROP COLUMN status;
ALTER TABLE listings DROP COLUMN updated_at;                  -- snapshot rows are never edited
ALTER TABLE listings RENAME COLUMN created_at TO listed_at;
ALTER TABLE listings ALTER COLUMN listed_at DROP DEFAULT;
ALTER TABLE listings ADD CONSTRAINT listings_core_facts_check CHECK (
    make IS NOT NULL AND model IS NOT NULL AND year IS NOT NULL AND mileage_km IS NOT NULL
    AND fuel IS NOT NULL AND transmission IS NOT NULL AND city IS NOT NULL AND price_pkr IS NOT NULL);
COMMENT ON TABLE listings IS
    'Read-only PakWheels market snapshot (2025). Not live ads; descriptions are synthetic.';
COMMENT ON COLUMN listings.listed_at IS 'Synthetic listing date inside the snapshot window.';

-- 3. users: a few demo users with allowlisted test emails (DEMO_EMAIL_ALLOWLIST).
UPDATE pending_approvals SET decided_by = NULL WHERE decided_by IS NOT NULL;
DELETE FROM users;
ALTER TABLE users DROP CONSTRAINT users_check;                -- role = 'seller' <=> seller_type
ALTER TABLE users DROP COLUMN phone;
ALTER TABLE users DROP COLUMN role;
ALTER TABLE users DROP COLUMN seller_type;
ALTER TABLE users DROP COLUMN account_age_days;
ALTER TABLE users ADD COLUMN email text NOT NULL;
-- Deferred, so re-seeding can swap emails between demo users when the allowlist is reordered.
ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email) DEFERRABLE INITIALLY DEFERRED;
ALTER TABLE users ADD CONSTRAINT users_email_check CHECK (email ~ '^[^@\s]+@[^@\s]+\.[^@\s]+$');
COMMENT ON TABLE users IS 'Demo users only. Emails must be on DEMO_EMAIL_ALLOWLIST.';

-- 4. pending_approvals: external actions (email, calendar) waiting for the user's approval.
ALTER TABLE pending_approvals
    ADD COLUMN action_type text  NOT NULL CHECK (action_type IN ('send_email', 'create_event')),
    ADD COLUMN target      text  NOT NULL,                    -- recipient email or calendar id
    ADD COLUMN payload     jsonb NOT NULL DEFAULT '{}';       -- the message or event to send
COMMENT ON TABLE pending_approvals IS
    'External actions wait here for the user''s approval (LangGraph interrupt on the agent side).';
