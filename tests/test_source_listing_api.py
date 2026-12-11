"""REST routes and RagClient for source / facet / chunk / insight listings."""
from __future__ import annotations

import uuid
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from rag.api.main import create_app
from rag.api_client import RagClient

SID = str(uuid.uuid4())
COLON_VALUE = "The AI Daily Brief: Artificial Intelligence News"
SCOPE = [
    ("filter", "kind:youtube"),
    ("filter", f"source:{COLON_VALUE}"),
    ("filter", "source:IBM Technology"),
    ("date_from", "2026-11-27"),
    ("date_to", "2026-12-10"),
    ("source_id", SID),
]
EXPECTED_FILTERS = {
    "kind": ["youtube"],
    "source": [COLON_VALUE, "IBM Technology"],
    "date_from": "2026-11-27",
    "date_to": "2026-12-10",
}


def _client() -> TestClient:
    return TestClient(create_app())


# --- sources ---------------------------------------------------------------------


@patch("rag.api.routes.sources.list_recent_sources")
def test_sources_route_takes_the_search_filter_vocabulary(mock_list):
    mock_list.return_value = {"sources": [], "total": 0}

    response = _client().get("/api/sources", params=[("limit", "5"), ("offset", "10"), ("q", "x"), *SCOPE])

    assert response.status_code == 200
    mock_list.assert_called_once_with(
        limit=5, offset=10, filters=EXPECTED_FILTERS, source_ids=[SID], q="x"
    )
    assert response.json()["limit"] == 5 and response.json()["offset"] == 10


@patch("rag.api.routes.sources.list_recent_sources")
def test_sources_route_still_accepts_the_older_metadata_param_leniently(mock_list):
    mock_list.return_value = {"sources": [], "total": 0}

    response = _client().get("/api/sources", params=[("metadata", "kind:report"), ("metadata", "garbage")])

    assert response.status_code == 200
    assert mock_list.call_args.kwargs["filters"] == {"kind": ["report"]}


@pytest.mark.parametrize(
    "params",
    [
        [("filter", "no-colon")],
        [("date_from", "2026-13-40")],
        [("date_from", "2026-12-10"), ("date_to", "2026-11-01")],
        [("limit", "101")],
        [("limit", "0")],
        [("offset", "-1")],
    ],
)
@patch("rag.api.routes.sources.list_recent_sources")
def test_sources_route_rejects_bad_input_with_422(mock_list, params):
    response = _client().get("/api/sources", params=params)

    assert response.status_code == 422
    mock_list.assert_not_called()


@patch("rag.api.routes.sources.list_recent_sources", side_effect=ValueError("source id 'x' is not a valid UUID"))
def test_core_value_errors_become_422_not_500(_mock):
    response = _client().get("/api/sources", params=[("source_id", "x")])

    assert response.status_code == 422
    assert "not a valid UUID" in response.json()["detail"]


# --- facets ------------------------------------------------------------------------


@patch("rag.api.routes.sources.get_metadata_facets")
def test_facets_route_scopes_keys_and_returns_the_date_range(mock_facets):
    payload = {
        "facets": {"source": [{"value": "IBM Technology", "count": 3}]},
        "date_range": {"min": "2025-01-10", "max": "2026-12-11", "dated": 3, "undated": 0},
    }
    mock_facets.return_value = payload

    response = _client().get("/api/sources/facets", params=[("key", "source"), ("key", "show"), *SCOPE])

    assert response.status_code == 200 and response.json() == payload
    mock_facets.assert_called_once_with(EXPECTED_FILTERS, source_ids=[SID], keys=["source", "show"])


@patch("rag.api.routes.sources.get_metadata_facets")
def test_facets_route_without_arguments_is_library_wide(mock_facets):
    mock_facets.return_value = {"facets": {}, "date_range": {}}

    assert _client().get("/api/sources/facets").status_code == 200
    mock_facets.assert_called_once_with({}, source_ids=None, keys=None)


# --- chunks / insights -------------------------------------------------------------


@patch("rag.api.routes.chunks.list_chunks")
def test_chunks_route(mock_chunks):
    mock_chunks.return_value = {
        "chunks": [
            {
                "chunk_id": "c1",
                "source_id": SID,
                "chunk_index": 0,
                "parent_chunk_id": None,
                "token_count": 12,
                "content": "hello",
                "source_metadata": {"title": "T"},
            }
        ],
        "total": 40,
        "limit": 1,
        "offset": 3,
    }

    response = _client().get("/api/chunks", params=[("limit", "1"), ("offset", "3"), *SCOPE])

    assert response.status_code == 200
    assert response.json()["chunks"][0]["content"] == "hello" and response.json()["total"] == 40
    mock_chunks.assert_called_once_with(filters=EXPECTED_FILTERS, source_ids=[SID], limit=1, offset=3)


@patch("rag.api.routes.insights.list_insights")
def test_insights_route(mock_insights):
    mock_insights.return_value = {
        "insights": [
            {
                "insight_id": "i1",
                "insight": "text",
                "created_at": "2026-12-11T00:00:00Z",
                "topics": ["a"],
                "sources": [{"source_id": SID, "chunk_id": "c1", "chunk_index": 2, "source_metadata": {}}],
            }
        ],
        "total": 7,
        "limit": 20,
        "offset": 0,
    }

    response = _client().get("/api/insights", params=SCOPE)

    assert response.status_code == 200 and response.json()["insights"][0]["topics"] == ["a"]
    mock_insights.assert_called_once_with(filters=EXPECTED_FILTERS, source_ids=[SID], limit=20, offset=0)


@pytest.mark.parametrize("path", ["/api/chunks", "/api/insights"])
def test_chunks_and_insights_reject_a_bad_page_size(path):
    assert _client().get(path, params={"limit": "500"}).status_code == 422


# --- source detail -----------------------------------------------------------------


@patch("rag.api.routes.sources.get_source_detail")
def test_source_route_can_cut_the_markdown(mock_detail):
    mock_detail.return_value = {
        "source_id": SID,
        "name": "n",
        "file_name": "f",
        "file_type": "text/markdown",
        "storage_path": "/p",
        "metadata": {"title": "T"},
        "markdown_content": "abcdefghij",
    }

    body = _client().get(f"/api/sources/{SID}", params={"max_chars": "4"}).json()

    assert body["markdown_content"] == "abcd" and body["truncated"] is True and body["markdown_chars"] == 10
    full = _client().get(f"/api/sources/{SID}").json()
    assert full["markdown_content"] == "abcdefghij" and full["truncated"] is False


# --- RagClient ---------------------------------------------------------------------


def _capture():
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["path"] = req.url.path
        seen["params"] = req.url.params.multi_items()
        return httpx.Response(200, json={})

    return seen, RagClient.with_transport(httpx.MockTransport(handler))


FILTERS = {**EXPECTED_FILTERS}


def test_client_list_sources_serialises_the_scope():
    seen, client = _capture()
    with client:
        client.list_sources(limit=5, offset=10, q="x", filters=FILTERS, source_ids=[SID])

    assert seen["path"] == "/api/sources"
    assert seen["params"][:2] == [("limit", "5"), ("offset", "10")]
    for pair in SCOPE:
        assert pair in seen["params"]
    assert ("q", "x") in seen["params"]


def test_client_facets_chunks_and_insights():
    seen, client = _capture()
    with client:
        client.get_facets(filters=FILTERS, source_ids=[SID], keys=["source", "show"])
        assert seen["path"] == "/api/sources/facets"
        assert ("key", "source") in seen["params"] and ("key", "show") in seen["params"]
        assert ("filter", f"source:{COLON_VALUE}") in seen["params"]
        client.list_chunks(limit=3, offset=6, filters=FILTERS, source_ids=[SID])
        assert seen["path"] == "/api/chunks" and ("limit", "3") in seen["params"]
        client.list_insights(filters=FILTERS)
        assert seen["path"] == "/api/insights" and ("date_to", "2026-12-10") in seen["params"]
        client.get_source(SID, max_chars=500)
        assert seen["path"] == f"/api/sources/{SID}" and seen["params"] == [("max_chars", "500")]


def test_client_no_scope_sends_only_paging():
    seen, client = _capture()
    with client:
        client.get_facets()

    assert seen["params"] == []
