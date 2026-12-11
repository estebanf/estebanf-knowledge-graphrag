"""Faceted source filters: OR within a key, AND across keys, facets counted against the other keys."""
import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag.api.main import create_app
from rag.sources import (
    FACET_KEYS,
    get_metadata_facets,
    list_recent_sources,
    metadata_filter_sql,
)


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _Conn:
    def __init__(self, calls, rows_for):
        self._calls = calls
        self._rows_for = rows_for

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        self._calls.append((" ".join(sql.split()), tuple(params)))
        return _Result(self._rows_for(sql, params))


def _factory(calls, rows_for=lambda sql, params: []):
    return lambda: _Conn(calls, rows_for)


def test_no_filters_adds_nothing():
    assert metadata_filter_sql(None) == ("", [])
    assert metadata_filter_sql([]) == ("", [])


def test_same_key_values_are_or_and_different_keys_are_and():
    sql, params = metadata_filter_sql(
        [("kind", "youtube"), ("source", "A"), ("source", "B")]
    )

    assert sql == (
        " AND (s.metadata @> %s::jsonb) AND (s.metadata @> %s::jsonb OR s.metadata @> %s::jsonb)"
    )
    assert [json.loads(p) for p in params] == [
        {"kind": "youtube"},
        {"source": "A"},
        {"source": "B"},
    ]


def test_skip_key_leaves_that_key_out():
    sql, params = metadata_filter_sql(
        [("kind", "youtube"), ("source", "A")], skip_key="kind"
    )

    assert sql == " AND (s.metadata @> %s::jsonb)"
    assert [json.loads(p) for p in params] == [{"source": "A"}]


def test_none_facet_value_matches_sources_without_the_key():
    sql, params = metadata_filter_sql([("source", "(none)"), ("source", "A")])

    assert sql == " AND ((s.metadata->>%s) IS NULL OR s.metadata @> %s::jsonb)"
    assert params[0] == "source"
    assert json.loads(params[1]) == {"source": "A"}


def test_list_recent_sources_ands_different_keys():
    calls: list = []

    list_recent_sources(
        metadata_filters=[("kind", "youtube"), ("source", "A"), ("source", "B")],
        connection_factory=_factory(calls),
    )

    count_sql, count_params = calls[0]
    assert "AND (s.metadata @> %s::jsonb) AND (s.metadata @> %s::jsonb OR s.metadata @> %s::jsonb)" in count_sql
    assert [json.loads(p) for p in count_params] == [
        {"kind": "youtube"},
        {"source": "A"},
        {"source": "B"},
    ]


def test_facets_count_each_key_against_the_other_keys_only():
    calls: list = []

    get_metadata_facets(
        [("kind", "youtube"), ("source", "A")],
        connection_factory=_factory(calls),
    )

    by_key = {params[0]: (sql, params[1:]) for sql, params in calls}
    assert set(by_key) == set(FACET_KEYS)
    # the kind facet ignores the kind selection but honours source
    kind_sql, kind_params = by_key["kind"]
    assert [json.loads(p) for p in kind_params] == [{"source": "A"}]
    # the source facet ignores the source selection but honours kind
    source_sql, source_params = by_key["source"]
    assert [json.loads(p) for p in source_params] == [{"kind": "youtube"}]
    # an unselected key honours both selections
    domain_sql, domain_params = by_key["domain"]
    assert [json.loads(p) for p in domain_params] == [{"kind": "youtube"}, {"source": "A"}]


def test_facets_without_filters_are_corpus_wide():
    calls: list = []

    get_metadata_facets(connection_factory=_factory(calls))

    assert len(calls) == len(FACET_KEYS)
    assert all("@>" not in sql for sql, _ in calls)


def test_facets_shape():
    rows = {"kind": [("youtube", 3)]}

    def rows_for(sql, params):
        return rows.get(params[0], [])

    result = get_metadata_facets(connection_factory=_factory([], rows_for))

    assert result["kind"] == [{"value": "youtube", "count": 3}]
    assert result["source"] == []


@patch("rag.api.routes.sources.get_metadata_facets")
def test_facets_endpoint_forwards_metadata_selections(mock_facets):
    mock_facets.return_value = {"kind": [{"value": "youtube", "count": 2}]}

    response = TestClient(create_app()).get(
        "/api/sources/facets?metadata=kind%3Ayoutube&metadata=source%3AA&metadata=bad"
    )

    assert response.status_code == 200
    assert response.json() == {"facets": {"kind": [{"value": "youtube", "count": 2}]}}
    mock_facets.assert_called_once_with([("kind", "youtube"), ("source", "A")])


@patch("rag.api.routes.sources.get_metadata_facets")
def test_facets_endpoint_without_selections_is_corpus_wide(mock_facets):
    mock_facets.return_value = {}

    response = TestClient(create_app()).get("/api/sources/facets")

    assert response.status_code == 200
    mock_facets.assert_called_once_with([])
