"""CLI commands and MCP tools for source / facet / chunk / insight listings."""
from __future__ import annotations

import json
import uuid
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from rag import cli as cli_module
from rag.mcp_server import _build_server

SID = str(uuid.uuid4())
COLON_VALUE = "The AI Daily Brief: Artificial Intelligence News"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def api_env(monkeypatch):
    monkeypatch.setenv("RAG_SERVER_URL", "http://test")
    monkeypatch.setenv("RAG_API_KEY", "k")


@pytest.fixture
def fake_client(monkeypatch):
    client = MagicMock()
    client.__enter__.return_value = client
    client.__exit__.return_value = False
    monkeypatch.setattr(cli_module, "_get_client", lambda: client)
    return client


SCOPE_ARGS = [
    "--filter", "kind=youtube",
    "--filter", f"source={COLON_VALUE}",
    "--filter", "source=IBM Technology",
    "--since", "2026-11-27",
    "--until", "2026-12-10",
    "--source-id", SID,
]
EXPECTED_FILTERS = {
    "kind": "youtube",
    "source": [COLON_VALUE, "IBM Technology"],
    "date_from": "2026-11-27",
    "date_to": "2026-12-10",
}

SOURCES_PAGE = {
    "sources": [
        {
            "source_id": SID,
            "name": "UK1FYKOh-zs",
            "file_name": "UK1FYKOh-zs.txt",
            "metadata": {"title": "Why ERP projects fail", "source": "The ERP Perspective", "kind": "youtube", "date": "2026-03-06"},
            "created_at": "2026-12-11T12:00:00Z",
            "insight_count": 4,
        }
    ],
    "total": 37,
    "limit": 1,
    "offset": 5,
}


# --- sources list ----------------------------------------------------------------------


def test_sources_list_passes_the_same_scope_search_takes(runner, api_env, fake_client):
    fake_client.list_sources.return_value = SOURCES_PAGE

    result = runner.invoke(
        cli_module.app,
        ["sources", "list", *SCOPE_ARGS, "--limit", "1", "--offset", "5", "-q", "erp"],
        env={"COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    fake_client.list_sources.assert_called_once_with(
        limit=1, offset=5, q="erp", filters=EXPECTED_FILTERS, source_ids=[SID]
    )
    assert "Why ERP projects fail" in result.output
    assert "UK1FYKOh-zs" not in result.output
    assert "Showing 6-6 of 37" in result.output


def test_sources_list_json_is_what_the_api_returns(runner, api_env, fake_client):
    fake_client.list_sources.return_value = SOURCES_PAGE

    result = runner.invoke(cli_module.app, ["sources", "list", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.output) == SOURCES_PAGE
    fake_client.list_sources.assert_called_once_with(limit=20, offset=0, q=None, filters=None, source_ids=None)


def test_sources_list_bad_filter_is_a_one_line_error(runner, api_env, fake_client):
    result = runner.invoke(cli_module.app, ["sources", "list", "--filter", "nokey"])

    assert result.exit_code == 1
    assert "expected key=value" in result.output
    fake_client.list_sources.assert_not_called()


def test_sources_list_rejects_out_of_range_paging(runner, api_env, fake_client):
    assert runner.invoke(cli_module.app, ["sources", "list", "--limit", "101"]).exit_code != 0
    assert runner.invoke(cli_module.app, ["sources", "list", "--offset", "-1"]).exit_code != 0
    fake_client.list_sources.assert_not_called()


def test_sources_list_without_api_uses_the_same_core(runner):
    with patch("rag.sources.list_recent_sources", return_value={"sources": [], "total": 0}) as core:
        result = runner.invoke(cli_module.app, ["sources", "list", "--filter", "kind=report", "--limit", "3"])

    assert result.exit_code == 0, result.output
    kwargs = core.call_args.kwargs
    assert kwargs["filters"] == {"kind": "report"} and kwargs["limit"] == 3 and kwargs["offset"] == 0
    assert "No results" in result.output


# --- facets ------------------------------------------------------------------------------


FACETS = {
    "facets": {"source": [{"value": "IBM Technology", "count": 13}]},
    "date_range": {"min": "2025-01-10", "max": "2026-12-11", "dated": 9201, "undated": 100},
}


def test_sources_facets_scoped_with_keys(runner, api_env, fake_client):
    fake_client.get_facets.return_value = FACETS

    result = runner.invoke(cli_module.app, ["sources", "facets", *SCOPE_ARGS, "--key", "source", "--key", "show"])

    assert result.exit_code == 0, result.output
    fake_client.get_facets.assert_called_once_with(filters=EXPECTED_FILTERS, source_ids=[SID], keys=["source", "show"])
    assert "IBM Technology" in result.output
    assert "2025-01-10 to 2026-12-11 (9201 dated, 100 without a date)" in result.output


def test_sources_facets_json(runner, api_env, fake_client):
    fake_client.get_facets.return_value = FACETS

    result = runner.invoke(cli_module.app, ["sources", "facets", "--json"])

    assert json.loads(result.output) == FACETS
    fake_client.get_facets.assert_called_once_with(filters=None, source_ids=None, keys=None)


# --- chunks / insights -----------------------------------------------------------------------


def test_chunks_list(runner, api_env, fake_client):
    fake_client.list_chunks.return_value = {
        "chunks": [
            {
                "chunk_id": "c1",
                "source_id": SID,
                "chunk_index": 2,
                "token_count": 90,
                "content": "line one\n\nline two",
                "source_metadata": {"title": "Why ERP projects fail"},
            }
        ],
        "total": 12,
        "limit": 20,
        "offset": 0,
    }

    result = runner.invoke(cli_module.app, ["chunks", "list", *SCOPE_ARGS, "-n", "20"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    fake_client.list_chunks.assert_called_once_with(limit=20, offset=0, filters=EXPECTED_FILTERS, source_ids=[SID])
    assert "Why ERP projects fail" in result.output and "line one line two" in result.output
    assert "Showing 1-1 of 12" in result.output


def test_insights_list_json(runner, api_env, fake_client):
    payload = {"insights": [], "total": 0, "limit": 20, "offset": 0}
    fake_client.list_insights.return_value = payload

    result = runner.invoke(cli_module.app, ["insights", "list", "--filter", "kind=youtube", "--json"])

    assert json.loads(result.output) == payload
    fake_client.list_insights.assert_called_once_with(limit=20, offset=0, filters={"kind": "youtube"}, source_ids=None)


@pytest.mark.parametrize("group", ["chunks", "insights"])
def test_new_listing_commands_need_the_api(runner, group):
    result = runner.invoke(cli_module.app, [group, "list"])

    assert result.exit_code == 1
    assert "rag configure" in result.output


# --- rag source ----------------------------------------------------------------------------------


def test_source_command_json_and_max_chars(runner, api_env, fake_client):
    fake_client.get_source.return_value = {
        "source_id": SID,
        "markdown_content": "abcd",
        "markdown_chars": 10,
        "truncated": True,
        "metadata": {},
    }

    as_json = runner.invoke(cli_module.app, ["source", SID, "--max-chars", "4", "--json"])
    fake_client.get_source.assert_called_with(SID, max_chars=4)
    assert json.loads(as_json.output)["truncated"] is True

    as_text = runner.invoke(cli_module.app, ["source", SID, "--max-chars", "4"])
    assert "abcd" in as_text.output and "truncated at 4 of 10" in as_text.output


# --- MCP ---------------------------------------------------------------------------------------------


def _tool(name: str):
    for t in _build_server()._tool_manager.list_tools():
        if t.name == name:
            return t.fn
    raise AssertionError(f"MCP tool {name} missing")


def test_mcp_list_sources_merges_filters_with_the_older_metadata_list():
    with patch("rag.sources.list_recent_sources", return_value={"sources": [], "total": 0}) as core:
        _tool("list_sources")(
            limit=5,
            offset=10,
            filters={"source": ["A"], "date_from": "2026-11-27"},
            source_ids=[SID],
            q="x",
            metadata=["kind:youtube", f"source:{COLON_VALUE}", "bad"],
        )

    core.assert_called_once_with(
        limit=5,
        offset=10,
        filters={"source": ["A", COLON_VALUE], "date_from": "2026-11-27", "kind": ["youtube"]},
        source_ids=[SID],
        q="x",
    )


def test_mcp_list_sources_default_scope_is_none():
    with patch("rag.sources.list_recent_sources", return_value={"sources": [], "total": 0}) as core:
        _tool("list_sources")()

    assert core.call_args.kwargs["filters"] is None and core.call_args.kwargs["source_ids"] is None


def test_mcp_facets_chunks_insights_pass_the_scope_through():
    with patch("rag.sources.get_metadata_facets", return_value=FACETS) as facets:
        out = _tool("list_metadata_facets")(filters=EXPECTED_FILTERS, source_ids=[SID], keys=["source"])
    facets.assert_called_once_with(EXPECTED_FILTERS, source_ids=[SID], keys=["source"])
    assert out == FACETS

    with patch("rag.sources.list_chunks", return_value={"chunks": [], "total": 0}) as chunks:
        _tool("list_chunks")(limit=3, offset=6, filters=EXPECTED_FILTERS, source_ids=[SID])
    chunks.assert_called_once_with(filters=EXPECTED_FILTERS, source_ids=[SID], limit=3, offset=6)

    with patch("rag.sources.list_insights", return_value={"insights": [], "total": 0}) as insights:
        _tool("list_insights")(filters=EXPECTED_FILTERS)
    insights.assert_called_once_with(filters=EXPECTED_FILTERS, source_ids=None, limit=20, offset=0)


def test_mcp_get_source_truncates_and_reports_missing():
    detail = {"source_id": SID, "markdown_content": "abcdefghij", "metadata": {"title": "T"}}
    with patch("rag.sources.get_source_detail", return_value=detail):
        out = _tool("get_source")(SID, max_chars=4)
    assert out["markdown_content"] == "abcd" and out["truncated"] is True and out["markdown_chars"] == 10

    with patch("rag.sources.get_source_detail", return_value=None):
        with pytest.raises(ValueError, match="Source not found"):
            _tool("get_source")(SID)


def test_mcp_descriptions_explain_the_filters_and_the_min_score_default():
    server = _build_server()
    docs = {t.name: (t.description or "") for t in server._tool_manager.list_tools()}

    for name in ("search", "retrieve", "list_sources", "list_chunks", "list_insights", "list_metadata_facets"):
        assert "date_from" in docs[name] and "(none)" in docs[name], name
    assert "min_score" in docs["search"] and "0.7" in docs["search"]
    assert "offset" in docs["list_sources"] and "total" in docs["list_sources"]
