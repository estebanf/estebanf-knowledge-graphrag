from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag.api.main import create_app
from rag.retrieval import HybridSearchResults, InsightSearchResult, RetrievalCandidate


def _client() -> TestClient:
    return TestClient(create_app())


def _search_results() -> HybridSearchResults:
    return HybridSearchResults(
        chunks=[
            RetrievalCandidate(
                chunk_id="chunk-1",
                chunk="Search result chunk",
                source_id="source-1",
                source_path="/tmp/source-1.md",
                source_metadata={"kind": "report", "source": "Gartner"},
                score=0.82,
            )
        ],
        insights=[
            InsightSearchResult(
                score=0.91,
                insight="Key market insight",
                insight_id="insight-1",
                topics=["economics"],
                sources=[],
            )
        ],
    )


def _retrieve_results() -> dict:
    return {
        "retrieval_results": [
            {
                "score": 0.91,
                "chunk": "Root chunk",
                "chunk_id": "chunk-1",
                "source_id": "source-1",
                "source_path": "/tmp/source-1.md",
                "source_metadata": {"kind": "report", "source": "Gartner"},
                "related": [
                    {
                        "entity": "Economics",
                        "chunks": [
                            {
                                "score": 0.77,
                                "chunk": "Related chunk",
                                "chunk_id": "chunk-2",
                                "source_id": "source-1",
                                "source_path": "/tmp/source-1.md",
                                "source_metadata": {"kind": "report", "source": "Gartner"},
                            }
                        ],
                        "second_level_related": [],
                    }
                ],
            }
        ]
    }


def _source_detail() -> dict:
    return {
        "source_id": "source-1",
        "name": "Economics of GenAI",
        "file_name": "economics.md",
        "file_type": "text/markdown",
        "storage_path": "/tmp/source-1/original_economics.md",
        "metadata": {"kind": "report", "source": "Gartner"},
        "markdown_content": "# Economics\n\nBody",
    }


def _answer_models() -> list[dict]:
    return [
        {"id": "deepseek-v4-flash", "label": "DeepSeek V4 Flash", "default": True},
        {"id": "deepseek-v4-pro", "label": "DeepSeek V4 Pro", "default": False},
    ]


@patch("rag.api.main.get_graph_driver")
@patch("rag.api.main.get_connection")
def test_health_endpoint_reports_ready(mock_conn, mock_graph_driver):
    conn = mock_conn.return_value.__enter__.return_value
    conn.execute.return_value.fetchone.return_value = (1,)
    graph_driver = mock_graph_driver.return_value.__enter__.return_value
    graph_driver.session.return_value.__enter__.return_value.run.return_value = None

    response = _client().get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


@patch("rag.api.main.reconcile_schema")
def test_lifespan_survives_schema_reconciliation_failure(mock_reconcile):
    mock_reconcile.side_effect = RuntimeError("memgraph unreachable")

    with TestClient(create_app(), raise_server_exceptions=False) as client:
        response = client.get("/api/health")

    # The app must finish starting even when reconciliation fails; the health
    # check's own (unmocked) Memgraph/Postgres calls are what should fail here,
    # not lifespan startup itself.
    assert response.status_code in (200, 500)
    mock_reconcile.assert_called_once()


@patch("rag.api.routes.search.hybrid_search")
def test_search_endpoint_returns_ranked_results(mock_search):
    mock_search.return_value = _search_results()

    response = _client().post("/api/search", json={"query": "economics of agents"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["results"]["chunks"][0]["chunk_id"] == "chunk-1"
    assert payload["results"]["chunks"][0]["score"] == 0.82
    assert payload["results"]["insights"][0]["insight_id"] == "insight-1"
    assert payload["results"]["insights"][0]["insight"] == "Key market insight"
    mock_search.assert_called_once_with("economics of agents", limit=10, min_score=0.7, source_ids=[], filters={})


@patch("rag.api.routes.retrieve.retrieve")
def test_retrieve_endpoint_returns_nested_results(mock_retrieve):
    mock_retrieve.return_value = _retrieve_results()

    response = _client().post("/api/retrieve", json={"query": "economics of agents"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["retrieval_results"][0]["related"][0]["entity"] == "Economics"
    assert payload["retrieval_results"][0]["related"][0]["chunks"][0]["chunk_id"] == "chunk-2"
    mock_retrieve.assert_called_once()


@patch("rag.api.routes.retrieve.retrieve")
def test_retrieve_endpoint_returns_insights(mock_retrieve):
    mock_retrieve.return_value = {
        "retrieval_results": _retrieve_results()["retrieval_results"],
        "insights": [{"insight_id": "i1", "insight": "insight text", "score": 0.88, "sources": [], "related": []}],
    }

    response = _client().post("/api/retrieve", json={"query": "economics of agents"})

    assert response.status_code == 200
    data = response.json()
    assert "insights" in data
    assert data["insights"][0]["insight_id"] == "i1"


@patch("rag.api.routes.answer.get_supported_answer_models")
def test_answer_models_endpoint_returns_catalog(mock_get_models):
    mock_get_models.return_value = _answer_models()

    response = _client().get("/api/answer/models")

    assert response.status_code == 200
    assert response.json()["models"][0]["id"] == "deepseek-v4-flash"
    assert response.json()["models"][0]["default"] is True


@patch("rag.api.routes.answer.stream_answer")
def test_answer_stream_endpoint_streams_answer_then_results(mock_stream_answer):
    mock_stream_answer.return_value = iter([
        'event: answer_delta\ndata: {"delta":"Hello"}\n\n',
        'event: answer_delta\ndata: {"delta":" world"}\n\n',
        'event: results\ndata: {"retrieval_results":[{"chunk_id":"chunk-1"}]}\n\n',
    ])

    with _client().stream(
        "POST",
        "/api/answer/stream",
        json={"query": "economics of agents", "model": "google/gemma-4-31b-it"},
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert 'event: answer_delta\ndata: {"delta":"Hello"}' in body
    assert 'event: results\ndata: {"retrieval_results":[{"chunk_id":"chunk-1"}]}' in body
    mock_stream_answer.assert_called_once()


@patch("rag.api.routes.sources.get_source_detail")
def test_source_detail_endpoint_returns_markdown(mock_get_source_detail):
    mock_get_source_detail.return_value = _source_detail()

    response = _client().get("/api/sources/source-1")

    assert response.status_code == 200
    assert response.json()["markdown_content"] == "# Economics\n\nBody"
    mock_get_source_detail.assert_called_once_with("source-1")


@patch("rag.api.routes.sources.list_recent_sources")
def test_sources_list_endpoint_returns_recent_sources(mock_list_recent_sources):
    mock_list_recent_sources.return_value = {
        "sources": [
            {
                "source_id": "source-1",
                "name": "Economics of GenAI",
                "file_name": "economics.md",
                "file_type": "text/markdown",
                "metadata": {"kind": "report", "source": "Gartner"},
                "created_at": "2026-05-01T12:30:00Z",
                "insight_count": 3,
            }
        ],
        "total": 32,
    }

    response = _client().get("/api/sources?limit=20&offset=20")

    assert response.status_code == 200
    assert response.json()["sources"][0]["source_id"] == "source-1"
    assert response.json()["sources"][0]["created_at"] == "2026-05-01T12:30:00Z"
    assert response.json()["sources"][0]["insight_count"] == 3
    assert response.json()["total"] == 32
    assert response.json()["limit"] == 20
    assert response.json()["offset"] == 20
    mock_list_recent_sources.assert_called_once_with(limit=20, offset=20, filters={}, source_ids=None, q=None)


@patch("rag.api.routes.sources.list_recent_sources")
def test_sources_list_endpoint_accepts_metadata_filters(mock_list_recent_sources):
    mock_list_recent_sources.return_value = {"sources": [], "total": 0}

    response = _client().get("/api/sources?metadata=kind%3Areport&metadata=source%3AGartner")

    assert response.status_code == 200
    mock_list_recent_sources.assert_called_once_with(
        limit=20,
        offset=0,
        filters={"kind": ["report"], "source": ["Gartner"]},
        source_ids=None,
        q=None,
    )


@patch("rag.api.routes.sources.list_recent_sources")
def test_sources_list_endpoint_passes_q_to_list_recent_sources(mock_list_recent_sources):
    mock_list_recent_sources.return_value = {"sources": [], "total": 0}

    response = _client().get("/api/sources?q=climate")

    assert response.status_code == 200
    mock_list_recent_sources.assert_called_once_with(
        limit=20,
        offset=0,
        filters={},
        source_ids=None,
        q="climate",
    )


@patch("rag.api.routes.sources.list_recent_sources")
def test_sources_list_endpoint_passes_key_value_q(mock_list_recent_sources):
    mock_list_recent_sources.return_value = {"sources": [], "total": 0}

    response = _client().get("/api/sources?q=title%3Aquarterly")

    assert response.status_code == 200
    mock_list_recent_sources.assert_called_once_with(
        limit=20,
        offset=0,
        filters={},
        source_ids=None,
        q="title:quarterly",
    )


@patch("rag.api.routes.sources.list_source_insights")
def test_source_insights_endpoint_returns_topic_connections(mock_list_source_insights):
    mock_list_source_insights.return_value = [
        {
            "insight_id": "insight-1",
            "insight": "Agentic workflows lower marginal analysis cost.",
            "topics": ["economics", "automation"],
            "chunk_id": "chunk-1",
            "chunk_index": 2,
            "chunk_preview": "The shift towards agentic workflows...",
        }
    ]

    response = _client().get("/api/sources/source-1/insights")

    assert response.status_code == 200
    assert response.json()["insights"][0]["topics"] == ["economics", "automation"]
    assert response.json()["insights"][0]["chunk_id"] == "chunk-1"
    mock_list_source_insights.assert_called_once_with("source-1")


@patch("rag.api.routes.sources.get_source_detail")
def test_source_detail_endpoint_returns_404_when_missing(mock_get_source_detail):
    mock_get_source_detail.return_value = None

    response = _client().get("/api/sources/missing")

    assert response.status_code == 404
    assert response.json()["detail"] == "Source not found"


@patch("rag.api.routes.sources.get_source_detail")
def test_source_download_streams_original_file(mock_get_source_detail, tmp_path: Path):
    stored_file = tmp_path / "original_economics.md"
    stored_file.write_text("# Economics\n", encoding="utf-8")
    detail = _source_detail() | {"storage_path": str(stored_file)}
    mock_get_source_detail.return_value = detail

    response = _client().get("/api/sources/source-1/download")

    assert response.status_code == 200
    assert response.content == b"# Economics\n"
    assert "attachment; filename=\"economics.md\"" == response.headers["content-disposition"]


@patch("rag.api.routes.sources.get_source_detail")
def test_source_download_returns_404_when_file_missing(mock_get_source_detail, tmp_path: Path):
    detail = _source_detail() | {"storage_path": str(tmp_path / "missing.md")}
    mock_get_source_detail.return_value = detail

    response = _client().get("/api/sources/source-1/download")

    assert response.status_code == 404
    assert response.json()["detail"] == "Stored file not found"
