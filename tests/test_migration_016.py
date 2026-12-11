"""Validate migration 016 (index for newest-first insight listings)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIGRATION = ROOT / "scripts" / "migrate" / "016_insights_created_at_index.sql"


def _sql() -> str:
    return "\n".join(
        line for line in MIGRATION.read_text(encoding="utf-8").splitlines() if not line.strip().startswith("--")
    )


def test_migration_creates_the_listing_index_idempotently():
    sql = " ".join(_sql().split())

    assert "CREATE INDEX IF NOT EXISTS insights_created_at_id_idx ON insights (created_at DESC, id);" in sql


def test_index_columns_match_the_listing_order_by():
    from rag import sources

    source = Path(sources.__file__).read_text(encoding="utf-8")

    assert "ORDER BY i.created_at DESC, i.id" in source


def test_readme_and_agents_list_the_migration():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")

    assert "016_insights_created_at_index" in readme
    assert "`016_insights_created_at_index.sql`" in readme
    assert "016" in agents
