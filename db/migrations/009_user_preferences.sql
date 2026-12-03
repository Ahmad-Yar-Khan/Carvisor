-- Saved buyer preferences for the users MCP server (decision D46).
-- A JSON object validated by the server's Preferences model (budget, cities, makes, ...).
-- Low-risk write: the gateway lets agents save it without approval.

ALTER TABLE users ADD COLUMN preferences jsonb NOT NULL DEFAULT '{}'
    CHECK (jsonb_typeof(preferences) = 'object');
