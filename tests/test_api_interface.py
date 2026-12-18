"""Web form defaults and source metadata write safety; no live services."""
from contextlib import contextmanager
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient
from rag.api.main import create_app
from rag.api.routes import sources
from rag.api.routes.interface import effective_defaults
from rag.config import settings


def test_contract_covers_all_routes_without_credentials(monkeypatch):
    monkeypatch.setattr(settings, "OPENCODE_API_KEY", "never-expose-this-secret")
    app = create_app()
    r = TestClient(app).get("/api/interface")
    assert r.status_code == 200
    assert set(r.json()["schema"]["paths"]) == set(app.openapi()["paths"])
    assert "never-expose-this-secret" not in r.text
    assert set(r.json()["schema"]["components"]["schemas"]["SavedAnswerCreate"]["properties"]) == {"question", "answer", "model", "params", "evidence"}


def test_defaults_follow_operator_settings(monkeypatch):
    monkeypatch.setattr(settings, "RETRIEVAL_RESULT_COUNT", 13)
    monkeypatch.setattr(settings, "COMMUNITY_SOURCE_COOC_WEIGHT", .17)
    monkeypatch.setattr(settings, "THEME_REPORT_MODEL", "test-model")
    defaults = effective_defaults()
    for name in ("RetrieveRequest", "AnswerRequest", "RetrieveOptions"):
        assert defaults[name]["result_count"] == 13
    assert defaults["CommunityRequest"]["retrieve_options"]["result_count"] == 13
    assert defaults["CommunityOptions"]["source_cooc_weight"] == .17
    assert defaults["RegenerateThemeRequest"]["model"] == "test-model"


@pytest.fixture
def conn(monkeypatch):
    connection = MagicMock()
    connection.execute.return_value.fetchone.side_effect = [
        ({"title": "Before", "nested": [1, True]},),
        ("test", "Test", "test.md", "text/markdown", "/test.md", {"title": "After", "nested": [1, True]}, "# Test"),
    ]
    @contextmanager
    def get_connection():
        yield connection
    monkeypatch.setattr(sources, "get_connection", get_connection)
    monkeypatch.setattr(sources, "_write_audit_log", MagicMock())
    monkeypatch.setattr(sources, "get_source_detail", lambda id: {"source_id": id, "storage_path": "/test.md", "markdown_content": "# Test", "metadata": {"title": "A later writer", "nested": [False]}})
    return connection


def test_metadata_edit_uses_lock_and_preserves_json(conn):
    r = TestClient(create_app()).patch("/api/sources/test/metadata", json={"metadata": {"title": "After", "nested": [1, True]}, "expected_metadata": {"title": "Before", "nested": [1, True]}})
    assert r.status_code == 200
    assert r.json()["metadata"]["title"] == "After"
    assert r.json()["metadata"]["nested"] == [1, True]
    assert "FOR UPDATE" in conn.execute.call_args_list[0].args[0]
    assert conn.execute.call_args_list[1].args[1][0].obj == {"title": "After", "nested": [1, True]}
    conn.commit.assert_called_once()


def test_metadata_conflict_does_not_overwrite(conn):
    r = TestClient(create_app()).patch("/api/sources/test/metadata", json={"metadata": {"title": "New"}, "expected_metadata": {"title": "Stale"}})
    assert r.status_code == 409
    assert conn.execute.call_count == 1
    conn.commit.assert_not_called()


def test_missing_source_does_not_write(conn):
    conn.execute.return_value.fetchone.side_effect = None
    conn.execute.return_value.fetchone.return_value = None
    assert TestClient(create_app()).patch("/api/sources/test/metadata", json={"metadata": {}}).status_code == 404
    conn.commit.assert_not_called()


@pytest.mark.parametrize("metadata", [{"": "x"}, {" bad ": "x"}, {"date": "2026-02-30"}, {"date": "2026-1-1"}, {"date": 123}])
def test_invalid_metadata_rejected_before_db(metadata, conn):
    assert TestClient(create_app()).patch("/api/sources/test/metadata", json={"metadata": metadata}).status_code == 422
    conn.execute.assert_not_called()


def test_answer_stream_returns_safe_error_event(monkeypatch):
    from rag.api.routes import answer
    def failed_stream(**kwargs):
        raise RuntimeError("upstream exception containing a secret token")
        yield
    monkeypatch.setattr(answer, "stream_answer", failed_stream)
    response = TestClient(create_app()).post("/api/answer/stream", json={"query": "x", "model": "test"})
    assert response.status_code == 200
    assert "event: error" in response.text
    assert "secret token" not in response.text


def test_auth_header_is_not_exposed_as_an_operation_field():
    payload = TestClient(create_app()).get("/api/interface").json()
    for methods in payload["schema"]["paths"].values():
        for operation in methods.values():
            if isinstance(operation, dict):
                assert not any(p["name"].lower() == "authorization" for p in operation.get("parameters", []))


def test_source_name_edit_and_concurrent_rename(conn):
    conn.execute.return_value.fetchone.side_effect = [
        ({"title": "Before"}, "Old name"),
        ("test", "New name", "test.md", "text/markdown", "", {"title": "After"}, "body"),
    ]
    response = TestClient(create_app()).patch("/api/sources/test/metadata", json={
        "metadata": {"title": "After"}, "expected_metadata": {"title": "Before"},
        "name": "New name", "expected_name": "Old name",
    })
    assert response.status_code == 200
    assert response.json()["name"] == "New name"
    assert conn.execute.call_args_list[1].args[1][1:] == (True, "New name", "test")
    conn.reset_mock()
    conn.execute.return_value.fetchone.side_effect = [({"title": "After"}, "Someone renamed it")]
    response = TestClient(create_app()).patch("/api/sources/test/metadata", json={
        "metadata": {"title": "After"}, "name": "New name", "expected_name": "Old name",
    })
    assert response.status_code == 409
    conn.commit.assert_not_called()


def test_bulk_patch_preserves_each_sources_other_fields(conn):
    from uuid import UUID
    first = UUID("00000000-0000-0000-0000-000000000001")
    second = UUID("00000000-0000-0000-0000-000000000002")
    conn.execute.return_value.fetchall.return_value = [
        (first, {"title": "First", "owner": "a", "obsolete": True}),
        (second, {"title": "Second", "owner": "b", "other": [1, True]}),
    ]
    response = TestClient(create_app()).patch("/api/sources/metadata", json={
        "source_ids": [str(second), str(first), str(first)],
        "metadata": {"owner": "Esteban", "review": {"done": True}}, "remove_keys": ["obsolete"],
    })
    assert response.status_code == 200
    assert response.json()["updated"] == 2
    assert "ORDER BY id FOR UPDATE" in conn.execute.call_args_list[0].args[0]
    assert conn.execute.call_args_list[0].args[1][0] == [first, second]
    changes = [call.args[1][0].obj for call in conn.execute.call_args_list[1:]]
    assert changes == [
        {"title": "First", "owner": "Esteban", "review": {"done": True}},
        {"title": "Second", "owner": "Esteban", "other": [1, True], "review": {"done": True}},
    ]
    conn.commit.assert_called_once()


def test_bulk_missing_source_changes_nothing(conn):
    conn.execute.return_value.fetchall.return_value = []
    response = TestClient(create_app()).patch("/api/sources/metadata", json={
        "source_ids": ["00000000-0000-0000-0000-000000000001"], "metadata": {"owner": "a"},
    })
    assert response.status_code == 409
    assert conn.execute.call_count == 1
    conn.commit.assert_not_called()


@pytest.mark.parametrize("changes", [
    {"metadata": {}}, {"metadata": {"date": "invalid"}},
    {"metadata": {"owner": "x"}, "remove_keys": ["owner"]},
    {"remove_keys": [" "]},
])
def test_bulk_invalid_changes_do_not_write(conn, changes):
    response = TestClient(create_app()).patch("/api/sources/metadata", json={
        "source_ids": ["00000000-0000-0000-0000-000000000001"], **changes,
    })
    assert response.status_code == 422
    conn.execute.assert_not_called()


def test_bulk_can_remove_date_without_replacing_it(conn):
    conn.execute.return_value.fetchall.return_value = [("00000000-0000-0000-0000-000000000001", {"date": "2026-01-01", "title": "Keep"})]
    response = TestClient(create_app()).patch("/api/sources/metadata", json={
        "source_ids": ["00000000-0000-0000-0000-000000000001"], "remove_keys": ["date"],
    })
    assert response.status_code == 200
    assert conn.execute.call_args_list[1].args[1][0].obj == {"title": "Keep"}


def test_metadata_fields_include_custom_fields(conn):
    conn.execute.return_value.fetchall.return_value = [("custom_review",), ("title",)]
    assert TestClient(create_app()).get("/api/sources/metadata-fields").json() == {"fields": ["custom_review", "title"]}
    assert "deleted_at IS NULL" in conn.execute.call_args.args[0]


def test_metadata_autocomplete_is_bounded_and_literal(conn):
    conn.execute.return_value.fetchall.return_value = [("100%_done", 3)]
    response = TestClient(create_app()).get("/api/sources/metadata-values", params={"key": "owner'; DROP TABLE sources;--", "q": "100%_", "limit": 7})
    assert response.json() == {"values": [{"value": "100%_done", "count": 3}]}
    sql, params = conn.execute.call_args.args
    assert "DROP TABLE" not in sql
    assert params == ("owner'; DROP TABLE sources;--", "owner'; DROP TABLE sources;--", "%100\\%\\_%", 7)
