"""Source listing core: one filter scope for sources, facets, chunks and insights."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest

from rag.source_filters import filters_from_pairs, merge_filters
from rag.sources import (
    FACET_KEYS,
    get_metadata_facets,
    list_chunks,
    list_insights,
    list_recent_sources,
    scope_sql,
    truncate_source_detail,
)

SID = str(uuid.uuid4())
SID2 = str(uuid.uuid4())


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _Conn:
    """Records every statement and answers by the first matching marker."""

    def __init__(self, calls, answers):
        self._calls = calls
        self._answers = answers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        flat = " ".join(sql.split())
        self._calls.append((flat, tuple(params)))
        for marker, rows in self._answers:
            if marker in flat:
                return _Result(rows(params) if callable(rows) else rows)
        return _Result([])


def _factory(calls, answers=()):
    return lambda: _Conn(calls, list(answers))


# --- scope_sql -----------------------------------------------------------------


def test_scope_sql_is_empty_without_filters():
    assert scope_sql(None) == ("", [])
    assert scope_sql({}) == ("", [])


def test_scope_sql_ors_values_of_one_key_and_ands_keys():
    sql, params = scope_sql({"kind": "youtube", "source": ["A: B", "C"]})

    assert sql == " AND s.metadata ->> %s = %s AND s.metadata ->> %s = ANY(%s)"
    assert params == ["kind", "youtube", "source", ["A: B", "C"]]


def test_scope_sql_none_value_matches_missing_key_and_mixes_with_values():
    sql, params = scope_sql({"source": "(none)"})
    assert sql == " AND (s.metadata ->> %s) IS NULL"
    assert params == ["source"]

    sql, params = scope_sql({"source": ["(none)", "A", "B"]})
    assert sql == " AND (s.metadata ->> %s = ANY(%s) OR (s.metadata ->> %s) IS NULL)"
    assert params == ["source", ["A", "B"], "source"]


def test_scope_sql_date_bounds_require_a_valid_date():
    sql, params = scope_sql({"date_from": "2026-11-27", "date_to": "2026-12-10"})

    assert sql.count("metadata ->> 'date'") == 4
    assert params[1] == "2026-11-27" and params[3] == "2026-12-10"


def test_scope_sql_skip_key_and_source_ids():
    sql, params = scope_sql(
        {"kind": "youtube", "source": "A"}, [SID], skip_key="kind"
    )

    assert "kind" not in params
    assert params == ["source", "A", [SID]]
    assert sql.endswith(" AND s.id = ANY(%s::uuid[])")


def test_scope_sql_rejects_bad_input():
    with pytest.raises(ValueError, match="not a valid UUID"):
        scope_sql(None, ["nope"])
    with pytest.raises(ValueError, match="after"):
        scope_sql({"date_from": "2026-12-10", "date_to": "2026-11-01"})


# --- filter helpers --------------------------------------------------------------


def test_filters_from_pairs_keeps_colons_in_values():
    value = "The AI Daily Brief: Artificial Intelligence News"

    filters = filters_from_pairs([f"source:{value}", "source:Latent Space", "kind:youtube"])

    assert filters == {"source": [value, "Latent Space"], "kind": ["youtube"]}


def test_filters_from_pairs_strict_and_lenient():
    with pytest.raises(ValueError, match="key:value"):
        filters_from_pairs(["nokey"])
    assert filters_from_pairs(["nokey", "kind:youtube"], strict=False) == {"kind": ["youtube"]}
    assert filters_from_pairs(["kind:youtube"], date_from="2026-01-01") == {
        "kind": ["youtube"],
        "date_from": "2026-01-01",
    }


def test_merge_filters_unions_values_and_keeps_last_date():
    merged = merge_filters(
        {"source": "A", "date_from": "2026-01-01"},
        {"source": ["A", "B"], "kind": "youtube", "date_from": "2026-02-01"},
    )

    assert merged == {"source": ["A", "B"], "kind": ["youtube"], "date_from": "2026-02-01"}


# --- list_recent_sources -----------------------------------------------------------


def test_list_recent_sources_pages_then_counts_insights_for_the_page_only():
    created = datetime(2026, 12, 11, tzinfo=timezone.utc)
    calls: list = []
    result = list_recent_sources(
        limit=2,
        offset=4,
        filters={"kind": "youtube", "source": ["A", "B"], "date_from": "2026-11-27"},
        connection_factory=_factory(
            calls,
            [
                ("SELECT COUNT(*) FROM sources", [(37,)]),
                (
                    "FROM sources s WHERE",
                    [(uuid.UUID(SID), "n", "f.txt", "text/plain", {"title": "T"}, created)],
                ),
                ("FROM chunks c JOIN chunk_insights", [(uuid.UUID(SID), 5)]),
            ],
        ),
    )

    assert result["total"] == 37 and result["limit"] == 2 and result["offset"] == 4
    assert result["sources"][0]["source_id"] == SID
    assert result["sources"][0]["insight_count"] == 5
    count_sql, count_params = calls[0]
    assert "s.metadata ->> %s = ANY(%s)" in count_sql
    page_sql, page_params = calls[1]
    assert "ORDER BY s.created_at DESC, s.id LIMIT %s OFFSET %s" in page_sql
    assert page_params[-2:] == (2, 4)
    # the aggregate join only sees the page's ids, never the whole filtered set
    assert calls[2][1] == ([SID],)


def test_list_recent_sources_merges_legacy_pairs_and_source_ids():
    calls: list = []

    list_recent_sources(
        metadata_filters=[("kind", "youtube"), ("source", "A")],
        filters={"source": "B"},
        source_ids=[SID2],
        connection_factory=_factory(calls),
    )

    sql, params = calls[0]
    assert "s.metadata ->> %s = ANY(%s)" in sql
    assert any(isinstance(p, list) and sorted(p) == ["A", "B"] for p in params)
    assert [SID2] in params


def test_list_recent_sources_text_query_still_combines_with_filters():
    calls: list = []

    list_recent_sources(q="source:Gartner", filters={"kind": "report"}, connection_factory=_factory(calls))

    sql, params = calls[0]
    assert "s.metadata ->> %s = %s" in sql and "s.metadata->>%s ILIKE %s" in sql
    assert params[-2:] == ("source", "%Gartner%") or params[-2:] == ["source", "%Gartner%"]


@pytest.mark.parametrize("limit,offset", [(0, 0), (101, 0), (20, -1)])
def test_listings_reject_out_of_range_paging(limit, offset):
    for fn in (list_recent_sources, list_chunks, list_insights):
        with pytest.raises(ValueError):
            fn(limit=limit, offset=offset, connection_factory=_factory([]))


# --- facets ------------------------------------------------------------------------


def test_facets_count_each_key_against_the_other_keys_only():
    calls: list = []

    get_metadata_facets(
        {"kind": "youtube", "source": "A", "date_from": "2026-11-27"},
        keys=["kind", "source", "domain"],
        connection_factory=_factory(calls),
    )

    by_key = {params[0]: (sql, params[1:]) for sql, params in calls if sql.startswith("SELECT COALESCE")}
    assert list(by_key) == ["kind", "source", "domain"]
    assert by_key["kind"][1][:2] == ("source", "A")
    assert by_key["source"][1][:2] == ("kind", "youtube")
    assert by_key["domain"][1][:4] == ("kind", "youtube", "source", "A")
    # the date bound applies to every facet (valid-date guard + the >= comparison)
    assert all(sql.count("metadata ->> 'date'") == 2 for sql, _ in by_key.values())


def test_facets_default_keys_date_range_and_shape():
    calls: list = []

    def facet_rows(params):
        return [("youtube", 3), ("(none)", 1)] if params[0] == "kind" else []

    out = get_metadata_facets(
        connection_factory=_factory(
            calls,
            [
                ("SELECT COALESCE", facet_rows),
                ("SELECT min(d)", [("2025-01-10", "2026-12-11", 9201, 100)]),
            ],
        )
    )

    assert list(out["facets"]) == list(FACET_KEYS)
    assert out["facets"]["kind"] == [{"value": "youtube", "count": 3}, {"value": "(none)", "count": 1}]
    assert out["date_range"] == {"min": "2025-01-10", "max": "2026-12-11", "dated": 9201, "undated": 100}
    assert all("@>" not in sql for sql, _ in calls)


def test_facets_accept_any_metadata_key_and_legacy_pairs():
    calls: list = []

    get_metadata_facets(
        metadata_filters=[("kind", "youtube")],
        keys=["publisher", "publisher"],
        connection_factory=_factory(calls),
    )

    facet_calls = [c for c in calls if c[0].startswith("SELECT COALESCE")]
    assert len(facet_calls) == 1 and facet_calls[0][1][0] == "publisher"
    with pytest.raises(ValueError):
        get_metadata_facets(keys=[" "], connection_factory=_factory([]))


# --- chunks ------------------------------------------------------------------------


def test_list_chunks_uses_the_search_scope_and_reading_order():
    calls: list = []
    chunk_id, parent = uuid.uuid4(), uuid.uuid4()

    out = list_chunks(
        filters={"source": ["A", "B"]},
        source_ids=[SID],
        limit=5,
        offset=10,
        connection_factory=_factory(
            calls,
            [
                ("SELECT COUNT(*)", [(321,)]),
                ("SELECT c.id", [(chunk_id, uuid.UUID(SID), 3, parent, 480, "text", {"title": "T"})]),
            ],
        ),
    )

    assert out["total"] == 321 and out["limit"] == 5 and out["offset"] == 10
    assert out["chunks"] == [
        {
            "chunk_id": str(chunk_id),
            "source_id": SID,
            "chunk_index": 3,
            "parent_chunk_id": str(parent),
            "token_count": 480,
            "content": "text",
            "source_metadata": {"title": "T"},
        }
    ]
    sql, params = calls[1]
    assert "c.deleted_at IS NULL AND s.deleted_at IS NULL AND j.status = 'completed'" in sql
    assert "ORDER BY s.created_at DESC, s.id, c.chunk_index NULLS LAST, c.id LIMIT %s OFFSET %s" in sql
    assert params[-2:] == (5, 10)
    assert ["A", "B"] in params and [SID] in params


# --- insights ----------------------------------------------------------------------


def test_list_insights_pages_ids_first_and_groups_sources_per_insight():
    calls: list = []
    i1, i2 = uuid.uuid4(), uuid.uuid4()
    c1, c2, c3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    created = datetime(2026, 12, 11, tzinfo=timezone.utc)

    out = list_insights(
        filters={"kind": "youtube"},
        limit=2,
        connection_factory=_factory(
            calls,
            [
                ("SELECT COUNT(DISTINCT ci.insight_id)", [(568,)]),
                ("SELECT i.id FROM insights i", [(i1,), (i2,)]),
                (
                    "SELECT i.id, i.content",
                    [
                        (i1, "first", created, ["a", "b"], c1, 0, uuid.UUID(SID), {"title": "T1"}),
                        (i1, "first", created, ["b", "c"], c2, 4, uuid.UUID(SID2), {"title": "T2"}),
                        (i2, "second", created, [], c3, None, uuid.UUID(SID), {"title": "T1"}),
                    ],
                ),
            ],
        ),
    )

    assert out["total"] == 568 and out["limit"] == 2 and out["offset"] == 0
    assert [i["insight_id"] for i in out["insights"]] == [str(i1), str(i2)]
    first = out["insights"][0]
    assert first["topics"] == ["a", "b", "c"]
    assert [s["source_id"] for s in first["sources"]] == [SID, SID2]
    assert out["insights"][1]["sources"][0]["chunk_index"] is None
    ids_sql = calls[1][0]
    assert "ORDER BY i.created_at DESC, i.id LIMIT %s OFFSET %s" in ids_sql
    # the detail query is restricted to the page's ids and re-applies the scope
    detail_sql, detail_params = calls[2]
    assert "i.id = ANY(%s::uuid[])" in detail_sql and "s.metadata ->> %s = %s" in detail_sql
    assert detail_params[0] == [str(i1), str(i2)]


def test_list_insights_empty_page_skips_the_detail_query():
    calls: list = []

    out = list_insights(connection_factory=_factory(calls, [("SELECT COUNT(DISTINCT ci.insight_id)", [(0,)])]))

    assert out == {"insights": [], "total": 0, "limit": 20, "offset": 0}
    assert len(calls) == 2


# --- get_source truncation ------------------------------------------------------------


def test_truncate_source_detail():
    detail = {"source_id": SID, "markdown_content": "abcdefghij", "metadata": {}}

    full = truncate_source_detail(detail)
    assert full["markdown_content"] == "abcdefghij" and full["truncated"] is False and full["markdown_chars"] == 10

    cut = truncate_source_detail(detail, 4)
    assert cut["markdown_content"] == "abcd" and cut["truncated"] is True and cut["markdown_chars"] == 10
    assert detail["markdown_content"] == "abcdefghij"

    assert truncate_source_detail(detail, 10)["truncated"] is False
    with pytest.raises(ValueError):
        truncate_source_detail(detail, 0)
