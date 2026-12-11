"""Multi-value and date-range source filters across search, retrieve and the clients."""

from __future__ import annotations

import contextlib
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rag.source_filters import normalize_filters, source_filter_conditions

runner = CliRunner()
DATE_RE = r"^\d{4}-\d{2}-\d{2}$"


# --- normalize / SQL builder ---------------------------------------------------


def test_normalize_filters_keeps_strings_and_lists():
    assert normalize_filters({"kind": "youtube", "source": ["A", "B"]}) == {
        "kind": ["youtube"],
        "source": ["A", "B"],
    }
    assert normalize_filters(None) == {}
    assert normalize_filters({}) == {}


@pytest.mark.parametrize(
    "bad",
    [
        {"source": []},
        {"source": 3},
        {"source": ["ok", 3]},
        {"": "x"},
        {"date_from": "2026-13-01"},
        {"date_from": "26-01-01"},
        {"date_to": "yesterday"},
        {"date_from": 20260101},
        {"date_from": "2026-12-10", "date_to": "2026-12-01"},
    ],
)
def test_normalize_filters_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        normalize_filters(bad)


def test_conditions_single_value_is_equality():
    conditions, params = source_filter_conditions({"kind": "youtube"})
    assert conditions == ["s.metadata ->> %s = %s"]
    assert params == ["kind", "youtube"]


def test_conditions_list_value_is_any_and_keys_are_anded():
    conditions, params = source_filter_conditions({"kind": "youtube", "source": ["A", "B", "C"]})
    assert conditions == ["s.metadata ->> %s = %s", "s.metadata ->> %s = ANY(%s)"]
    assert params == ["kind", "youtube", "source", ["A", "B", "C"]]


def test_conditions_one_item_list_behaves_like_a_string():
    assert source_filter_conditions({"source": ["A"]}) == source_filter_conditions({"source": "A"})


def test_conditions_date_range_is_inclusive_and_guards_malformed_dates():
    conditions, params = source_filter_conditions({"date_from": "2026-11-27", "date_to": "2026-12-10"})
    assert conditions == [
        "s.metadata ->> 'date' ~ %s",
        "s.metadata ->> 'date' >= %s",
        "s.metadata ->> 'date' ~ %s",
        "s.metadata ->> 'date' <= %s",
    ]
    assert params == [DATE_RE, "2026-11-27", DATE_RE, "2026-12-10"]


def test_reserved_date_keys_are_not_read_as_metadata_keys():
    conditions, params = source_filter_conditions({"date_from": "2026-01-01"})
    assert "date_from" not in params
    assert all("metadata ->> %s" not in c for c in conditions)


def test_conditions_use_alias():
    conditions, _ = source_filter_conditions({"kind": "x"}, alias="src")
    assert conditions == ["src.metadata ->> %s = %s"]


def test_user_example_four_channels_one_site_last_two_weeks():
    filters = {
        "source": ["Nate B Jones", "Latent Space", "Healthcare IT Today", "Harvard Business Review", "AI Policy Perspectives"],
        "date_from": "2026-11-27",
    }
    conditions, params = source_filter_conditions(filters)
    assert conditions[0] == "s.metadata ->> %s = ANY(%s)"
    assert params[:2] == ["source", filters["source"]]
    assert params[-1] == "2026-11-27"


# --- chunk and insight SQL --------------------------------------------------------


def test_chunk_filter_sql_combines_base_conditions_scope_and_filters():
    from rag.retrieval import _build_chunk_filter_sql

    sql, params = _build_chunk_filter_sql(["id-1"], {"source": ["A", "B"], "date_from": "2026-01-01"})
    assert "c.deleted_at IS NULL" in sql
    assert "c.source_id = ANY(%s::uuid[])" in sql
    assert "s.metadata ->> %s = ANY(%s)" in sql
    assert "s.metadata ->> 'date' >= %s" in sql
    assert params == [["id-1"], "source", ["A", "B"], DATE_RE, "2026-01-01"]


def test_insight_scope_sql_is_empty_without_scope():
    from rag.retrieval import _insight_scope_sql

    assert _insight_scope_sql(None, None) == ("", [])
    assert _insight_scope_sql([], {}) == ("", [])


def test_insight_scope_sql_requires_an_in_scope_source():
    from rag.retrieval import _insight_scope_sql

    sql, params = _insight_scope_sql(None, {"source": ["A", "B"]})
    assert "EXISTS" in sql
    assert "FROM chunk_insights ci" in sql
    assert "ci.insight_id = i.id" in sql
    assert "s.metadata ->> %s = ANY(%s)" in sql
    assert params[-2:] == ["source", ["A", "B"]]


def test_insight_dense_retrieve_applies_scope_with_prefilter(monkeypatch):
    from rag.retrieval import insight_dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 1000)

    insight_dense_retrieve(conn, [0.1, 0.2], 20, filters={"source": ["A", "B"]})

    sql, params = conn.execute.call_args.args
    assert "EXISTS" in sql
    assert sql.index("EXISTS") < sql.index("ORDER BY binary_quantize")
    assert params[-5:] == ("[0.1,0.2]", 1000, "[0.1,0.2]", "[0.1,0.2]", 20)
    assert ["A", "B"] in params


def test_insight_dense_retrieve_applies_scope_without_prefilter(monkeypatch):
    from rag.retrieval import insight_dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 0)

    insight_dense_retrieve(conn, [0.1], 20, source_ids=["s1"])

    sql, params = conn.execute.call_args.args
    assert "EXISTS" in sql
    assert params[0] == "[0.1]"
    assert params[-2:] == ("[0.1]", 20)
    assert ["s1"] in params


def test_insight_dense_retrieve_unfiltered_sql_is_unchanged(monkeypatch):
    from rag.retrieval import insight_dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 1000)

    insight_dense_retrieve(conn, [0.1, 0.2, 0.3], 20)

    sql, params = conn.execute.call_args.args
    assert "EXISTS" not in sql
    assert params == ("[0.1,0.2,0.3]", 1000, "[0.1,0.2,0.3]", "[0.1,0.2,0.3]", 20)


@pytest.mark.parametrize("config", ["english", "simple"])
def test_insight_sparse_retrieve_applies_scope(monkeypatch, config):
    from rag.retrieval import insight_sparse_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_TEXT_SEARCH_CONFIG", config)

    insight_sparse_retrieve(conn, "ai policy", 20, filters={"kind": "substack"})

    sql, params = conn.execute.call_args.args
    assert "EXISTS" in sql
    assert sql.index("@@ query.tsq") < sql.index("EXISTS") < sql.index("ORDER BY score")
    assert params[-3:] == ("kind", "substack", 20)
    assert sql.count("%s") == len(params)


def test_filter_insight_ids_in_scope_passthrough_and_query():
    from rag.retrieval import filter_insight_ids_in_scope

    conn = MagicMock()
    assert filter_insight_ids_in_scope(conn, ["i1", "i2"], None, None) == {"i1", "i2"}
    conn.execute.assert_not_called()
    assert filter_insight_ids_in_scope(conn, [], None, {"kind": "x"}) == set()

    conn.execute.return_value.fetchall.return_value = [("i2",)]
    assert filter_insight_ids_in_scope(conn, ["i1", "i2"], None, {"kind": "x"}) == {"i2"}
    sql = conn.execute.call_args.args[0]
    assert "EXISTS" in sql and "i.id = ANY(%s::uuid[])" in sql


# --- retrieval plumbing --------------------------------------------------------------


def test_hybrid_search_passes_scope_to_all_three_legs(monkeypatch):
    from rag import retrieval

    seen = {}

    def fake_dense(conn, query, *, source_ids, filters, top_n, vector):
        seen["dense"] = (source_ids, filters)
        return []

    def fake_sparse(conn, query, *, source_ids, filters, top_n):
        seen["sparse"] = (source_ids, filters)
        return []

    def fake_insights(query, *, vector, limit, min_score, conn, source_ids=None, filters=None):
        seen["insights"] = (source_ids, filters)
        return []

    @contextlib.contextmanager
    def fake_connection():
        yield MagicMock()

    monkeypatch.setattr(retrieval, "get_embeddings", lambda texts: [[0.1]])
    monkeypatch.setattr(retrieval, "dense_retrieve", fake_dense)
    monkeypatch.setattr(retrieval, "sparse_retrieve", fake_sparse)
    monkeypatch.setattr(retrieval, "insight_hybrid_search", fake_insights)
    monkeypatch.setattr(retrieval, "get_connection", fake_connection)
    monkeypatch.setattr(retrieval, "_expand_chunk_texts", lambda conn, ids: {})

    filters = {"source": ["A", "B"], "date_from": "2026-11-27"}
    retrieval.hybrid_search("q", limit=5, min_score=0.0, source_ids=["s1"], filters=filters)

    assert seen == {
        "dense": (["s1"], filters),
        "sparse": (["s1"], filters),
        "insights": (["s1"], filters),
    }


def test_hybrid_search_without_scope_is_unfiltered(monkeypatch):
    from rag import retrieval

    seen = {}
    monkeypatch.setattr(retrieval, "get_embeddings", lambda texts: [[0.1]])
    monkeypatch.setattr(retrieval, "dense_retrieve", lambda *a, **k: seen.setdefault("dense", (k["source_ids"], k["filters"])) and [])
    monkeypatch.setattr(retrieval, "sparse_retrieve", lambda *a, **k: [])
    monkeypatch.setattr(
        retrieval, "insight_hybrid_search",
        lambda *a, **k: seen.setdefault("insights", (k["source_ids"], k["filters"])) and [],
    )

    @contextlib.contextmanager
    def fake_connection():
        yield MagicMock()

    monkeypatch.setattr(retrieval, "get_connection", fake_connection)
    monkeypatch.setattr(retrieval, "_expand_chunk_texts", lambda conn, ids: {})
    retrieval.hybrid_search("q", limit=5, min_score=0.0)
    assert seen["dense"] == ([], {})
    assert seen["insights"] == ([], {})


def test_insight_first_stage_retrieval_applies_scope(monkeypatch):
    from rag.retrieval import InsightSearchResult, run_insight_first_stage_retrieval

    calls = []

    def fake_insight_search(query_text, *, vector, limit, min_score, conn, source_ids=None, filters=None):
        calls.append((source_ids, filters))
        return [InsightSearchResult(score=0.9, insight="x", insight_id="i1", topics=[], sources=[])]

    monkeypatch.setattr("rag.retrieval.insight_hybrid_search", fake_insight_search)
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] * 4 for _ in texts])
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_FUSED_CANDIDATE_COUNT", 20)

    filters = {"source": ["A", "B"]}
    run_insight_first_stage_retrieval(
        conn=object(), query="policy change", variants={"original": "policy change"},
        source_ids=["s1"], filters=filters, rrf_k=60, trace_logger=None,
    )
    assert calls == [(["s1"], filters)]


def test_expand_seed_insight_drops_related_insights_outside_scope(monkeypatch):
    from rag.retrieval import InsightSearchResult, expand_seed_insight

    related = [
        {"insight_id": "in-scope", "content": "keep me", "similarity": 0.9},
        {"insight_id": "out-of-scope", "content": "drop me", "similarity": 0.95},
    ]
    sub_queries = []
    monkeypatch.setattr("rag.retrieval._load_related_insights", lambda *a, **k: related)
    monkeypatch.setattr("rag.retrieval._fetch_insight_sources_and_topics", lambda *a, **k: {})
    monkeypatch.setattr(
        "rag.retrieval.filter_insight_ids_in_scope", lambda conn, ids, source_ids, filters: {"in-scope"}
    )
    monkeypatch.setattr(
        "rag.retrieval._generate_insight_sub_query",
        lambda original_query, insight, trace_logger=None: sub_queries.append(insight) or "sub query",
    )
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] for _ in texts])
    second_hop_scope = []
    monkeypatch.setattr(
        "rag.retrieval.insight_hybrid_search",
        lambda *a, **k: second_hop_scope.append((k["source_ids"], k["filters"])) or [],
    )

    seed = InsightSearchResult(score=0.95, insight="seed", insight_id="seed", topics=[], sources=[])
    filters = {"kind": "youtube"}
    result = expand_seed_insight(
        seed, "q", conn=object(), driver=object(), trace_logger=None, filters=filters
    )

    first_hop = result["related"][0]["insights"]
    assert [i["insight_id"] for i in first_hop] == ["in-scope"]
    assert sub_queries == ["keep me"]
    assert second_hop_scope == [(None, filters)]


def test_expand_seed_insight_without_scope_keeps_all_related(monkeypatch):
    from rag.retrieval import InsightSearchResult, expand_seed_insight

    related = [{"insight_id": "a", "content": "A", "similarity": 0.9}, {"insight_id": "b", "content": "B", "similarity": 0.8}]
    monkeypatch.setattr("rag.retrieval._load_related_insights", lambda *a, **k: related)
    monkeypatch.setattr("rag.retrieval._fetch_insight_sources_and_topics", lambda *a, **k: {})
    monkeypatch.setattr("rag.retrieval._generate_insight_sub_query", lambda *a, **k: "")
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [])
    monkeypatch.setattr(
        "rag.retrieval.filter_insight_ids_in_scope",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called without a scope")),
    )
    seed = InsightSearchResult(score=0.95, insight="seed", insight_id="seed", topics=[], sources=[])
    result = expand_seed_insight(seed, "q", conn=object(), driver=object(), trace_logger=None)
    assert [i["insight_id"] for i in result["related"][0]["insights"]] == ["a", "b"]


# --- REST API ------------------------------------------------------------------------------


def _api_client() -> TestClient:
    from rag.api.main import create_app

    return TestClient(create_app())


def _empty_results():
    from rag.retrieval import HybridSearchResults

    return HybridSearchResults(chunks=[], insights=[])


@patch("rag.api.routes.search.hybrid_search")
def test_api_search_passes_list_and_date_filters(mock_search):
    mock_search.return_value = _empty_results()
    filters = {"source": ["A", "B"], "kind": "youtube", "date_from": "2026-11-27"}
    response = _client_post("/api/search", {"query": "q", "filters": filters, "source_ids": ["s1"]})
    assert response.status_code == 200
    mock_search.assert_called_once_with("q", limit=10, min_score=0.7, source_ids=["s1"], filters=filters)


@pytest.mark.parametrize(
    "filters",
    [{"source": []}, {"date_from": "2026-02-30"}, {"date_from": "2026-12-10", "date_to": "2026-12-01"}, {"source": [1]}],
)
def test_api_rejects_invalid_filters_with_422(filters):
    for path in ("/api/search", "/api/retrieve"):
        response = _client_post(path, {"query": "q", "filters": filters})
        assert response.status_code == 422, (path, filters, response.text)


@patch("rag.api.routes.retrieve.retrieve")
def test_api_retrieve_passes_list_filters(mock_retrieve):
    mock_retrieve.return_value = {"retrieval_results": [], "insights": []}
    filters = {"source": ["A", "B"], "date_to": "2026-12-10"}
    response = _client_post("/api/retrieve", {"query": "q", "filters": filters})
    assert response.status_code == 200
    assert mock_retrieve.call_args.kwargs["filters"] == filters


def _client_post(path: str, body: dict):
    return _api_client().post(path, json=body)


# --- CLI ---------------------------------------------------------------------------------------


def test_parse_filters_groups_repeated_keys_and_adds_dates():
    from rag.cli import _parse_filters

    filters = _parse_filters(
        ["source=A", "source=B", "kind=youtube"], since="2026-11-27", until="2026-12-10"
    )
    assert filters == {
        "source": ["A", "B"],
        "kind": "youtube",
        "date_from": "2026-11-27",
        "date_to": "2026-12-10",
    }
    assert _parse_filters(None) == {}


def test_parse_filters_rejects_bad_dates_and_missing_equals():
    from rag.cli import _parse_filters

    with pytest.raises(ValueError):
        _parse_filters(None, since="last week")
    with pytest.raises(ValueError):
        _parse_filters(["source"], None)


@patch("rag.cli.hybrid_search")
def test_search_command_passes_repeated_filters_and_dates(mock_search):
    from rag.cli import app

    mock_search.return_value = _empty_results()
    result = runner.invoke(
        app,
        ["search", "q", "--filter", "source=A", "--filter", "source=B", "--since", "2026-11-27", "--source-id", "s1"],
    )
    assert result.exit_code == 0, result.output
    mock_search.assert_called_once_with(
        "q",
        limit=mock_search.call_args.kwargs["limit"],
        min_score=mock_search.call_args.kwargs["min_score"],
        source_ids=["s1"],
        filters={"source": ["A", "B"], "date_from": "2026-11-27"},
    )


def test_search_command_rejects_bad_date():
    from rag.cli import app

    result = runner.invoke(app, ["search", "q", "--since", "nope"])
    assert result.exit_code == 1
    assert "YYYY-MM-DD" in result.output


@patch("rag.cli.retrieve")
def test_retrieve_command_passes_repeated_filters_and_dates(mock_retrieve):
    from rag.cli import app

    mock_retrieve.return_value = {"retrieval_results": [], "insights": []}
    result = runner.invoke(
        app,
        ["retrieve", "q", "--filter", "source=A", "--filter", "source=B", "--since", "2026-11-27", "--until", "2026-12-10"],
    )
    assert result.exit_code == 0, result.output
    assert mock_retrieve.call_args.kwargs["filters"] == {
        "source": ["A", "B"],
        "date_from": "2026-11-27",
        "date_to": "2026-12-10",
    }


def test_api_client_search_sends_scope():
    import httpx

    from rag.api_client import RagClient

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": {"chunks": [], "insights": []}})

    client = RagClient.with_transport(httpx.MockTransport(handler))
    client.search("q", limit=3, min_score=0.5, source_ids=["s1"], filters={"source": ["A", "B"]})
    assert captured["body"] == {
        "query": "q", "limit": 3, "min_score": 0.5, "source_ids": ["s1"], "filters": {"source": ["A", "B"]},
    }
    client.search("q", limit=3, min_score=0.5)
    assert captured["body"] == {"query": "q", "limit": 3, "min_score": 0.5}


# --- MCP ---------------------------------------------------------------------------------------


def test_mcp_search_and_retrieve_forward_filters():
    from rag.mcp_server import _build_server

    server = _build_server()
    tools = {t.name: t.fn for t in server._tool_manager.list_tools()}
    filters = {"source": ["A", "B"], "date_from": "2026-11-27"}
    with patch("rag.retrieval.hybrid_search") as mock_search:
        mock_search.return_value = _empty_results()
        tools["search"]("q", filters=filters)
        assert mock_search.call_args.kwargs["filters"] == filters
        tools["search"]("q")
        assert mock_search.call_args.kwargs["filters"] == {}
    # autospec: a call that omits one of retrieve()'s required keyword-only
    # arguments raises TypeError here, exactly as it did against the real function.
    with patch("rag.retrieval.retrieve", autospec=True) as mock_retrieve:
        mock_retrieve.return_value = {}
        tools["retrieve"]("q", filters=filters)
        assert mock_retrieve.call_args.kwargs["filters"] == filters


def test_mcp_retrieve_supplies_every_required_argument_of_retrieve():
    from rag.mcp_server import _build_server

    server = _build_server()
    tool = next(t for t in server._tool_manager.list_tools() if t.name == "retrieve")
    with patch("rag.retrieval.retrieve", autospec=True) as mock_retrieve:
        mock_retrieve.return_value = {"retrieval_results": [], "insights": []}
        assert tool.fn("q") == {"retrieval_results": [], "insights": []}
    kwargs = mock_retrieve.call_args.kwargs
    assert kwargs["query"] == "q"
    assert kwargs["source_ids"] == [] and kwargs["filters"] == {}
    assert kwargs["trace"] is False and kwargs["trace_printer"] is None
