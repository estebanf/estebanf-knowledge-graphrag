-- Index for listing insights newest-first (`rag insights list`, GET /api/insights,
-- the MCP list_insights tool). Without it, picking the newest 20 insights in a
-- broad filter (for example kind=youtube, ~500k insights) sorts the whole match
-- set, about 1.2 s on the live corpus; with it Postgres can walk the newest
-- insights and stop once a page is full.
--
-- Safe to run on any database that has the insights table (migration 007) and
-- to re-run. Building the index takes a lock that blocks inserts into
-- `insights` for a few seconds, so run it while no ingestion job is active.

CREATE INDEX IF NOT EXISTS insights_created_at_id_idx
  ON insights (created_at DESC, id);
