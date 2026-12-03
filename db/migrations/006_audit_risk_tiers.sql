-- audit_log.risk_tier uses the gateway's three tiers (policies.yaml): read / write / external.
-- 002 allowed 'destructive', a leftover from the marketplace design (moderator approvals).
-- In the copilot the risky calls are external actions (email, calendar), which need approval.
-- No row can hold 'destructive' yet (the gateway doesn't exist), so no data is rewritten;
-- if one did, adding the constraint fails and the migration rolls back.
ALTER TABLE audit_log DROP CONSTRAINT audit_log_risk_tier_check;
ALTER TABLE audit_log ADD CONSTRAINT audit_log_risk_tier_check
    CHECK (risk_tier IN ('read', 'write', 'external'));
COMMENT ON COLUMN audit_log.risk_tier IS 'Gateway risk tier: read | write | external (needs approval).';
