import uuid
from typing import Callable

from rag.db import get_connection
from rag.source_filters import (
    DATE_KEY,
    NONE_VALUE,
    merge_filters,
    normalize_filters,
    source_filter_conditions,
)


def get_source_detail(
    source_id: str,
    *,
    connection_factory: Callable = get_connection,
) -> dict | None:
    with connection_factory() as conn:
        row = conn.execute(
            """
            SELECT id, name, file_name, file_type, storage_path, metadata, markdown_content
            FROM sources
            WHERE id = %s AND deleted_at IS NULL
            """,
            (source_id,),
        ).fetchone()

    if row is None:
        return None

    # Existing CLI tests stub a legacy one-column markdown-only query result.
    if len(row) == 1:
        return {
            "source_id": source_id,
            "name": None,
            "file_name": None,
            "file_type": None,
            "storage_path": "",
            "metadata": {},
            "markdown_content": row[0] or "",
        }

    return {
        "source_id": str(row[0]),
        "name": row[1],
        "file_name": row[2],
        "file_type": row[3],
        "storage_path": row[4] or "",
        "metadata": row[5] or {},
        "markdown_content": row[6] or "",
    }


def truncate_source_detail(detail: dict, max_chars: int | None = None) -> dict:
    """``detail`` with its markdown cut to ``max_chars`` and ``markdown_chars`` / ``truncated`` filled in."""
    if max_chars is not None and (not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1):
        raise ValueError(f"max_chars must be a positive integer, got {max_chars!r}")
    content = detail.get("markdown_content") or ""
    result = dict(detail)
    result["markdown_chars"] = len(content)
    result["truncated"] = max_chars is not None and len(content) > max_chars
    if max_chars is not None:
        result["markdown_content"] = content[:max_chars]
    return result


MAX_PAGE_SIZE = 100
DEFAULT_PAGE_SIZE = 20
# Keys listed by default when asking which metadata values can be filtered on.
FACET_KEYS = ("kind", "source", "domain", "author", "show", "substack", "publisher")
_ISO_DATE_SQL = r"^\d{4}-\d{2}-\d{2}$"
_COMPLETED_CHUNKS = (
    "c.deleted_at IS NULL AND s.deleted_at IS NULL AND j.status = 'completed'"
)


def _validate_page(limit: int, offset: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError(f"limit must be an integer between 1 and {MAX_PAGE_SIZE}, got {limit!r}")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError(f"offset must be an integer >= 0, got {offset!r}")


def _clean_source_ids(source_ids: list[str] | None) -> list[str]:
    cleaned: list[str] = []
    for value in source_ids or []:
        try:
            cleaned.append(str(uuid.UUID(str(value).strip())))
        except ValueError:
            raise ValueError(f"source id {value!r} is not a valid UUID") from None
    return cleaned


def _legacy_filters(metadata_filters: list[tuple[str, str]] | None) -> dict:
    """The old ``(key, value)`` pair list as a filter map (same key = any of its values)."""
    grouped: dict[str, list[str]] = {}
    for key, value in metadata_filters or []:
        grouped.setdefault(key, []).append(value)
    return {k: v[0] if len(v) == 1 else v for k, v in grouped.items()}


def scope_sql(
    filters: dict | None = None,
    source_ids: list[str] | None = None,
    *,
    alias: str = "s",
    skip_key: str | None = None,
) -> tuple[str, list]:
    """SQL fragment (leading ``AND``) restricting ``<alias>`` sources to a filter scope.

    One vocabulary for every listing and for search: a key with several values is
    OR'd, different keys are AND'd, ``date_from`` / ``date_to`` bound the ``date``
    metadata and ``(none)`` matches sources lacking the key. ``skip_key`` leaves one
    key out, which is how a facet is counted against every selection but its own.
    """
    normalized = normalize_filters(filters)
    if skip_key:
        normalized.pop(skip_key, None)
    conditions, params = source_filter_conditions(normalized, alias=alias)
    ids = _clean_source_ids(source_ids)
    if ids:
        conditions.append(f"{alias}.id = ANY(%s::uuid[])")
        params.append(ids)
    return "".join(f" AND {c}" for c in conditions), params


def get_metadata_facets(
    filters: dict | None = None,
    *,
    source_ids: list[str] | None = None,
    keys: list[str] | tuple[str, ...] | None = None,
    metadata_filters: list[tuple[str, str]] | None = None,
    connection_factory: Callable = get_connection,
) -> dict:
    """Which metadata values exist, and how many sources carry each.

    Every key is counted against the selections on the *other* keys, so choosing
    ``kind=youtube`` leaves only YouTube channels under ``source``. The ``date``
    metadata is summarised as a range of the sources in scope rather than one row
    per day. ``keys`` limits the listing to chosen metadata keys (default
    ``FACET_KEYS``).
    """
    scope = merge_filters(filters, _legacy_filters(metadata_filters))
    facet_keys: list[str] = []
    for key in keys or FACET_KEYS:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("facet keys must be non-empty strings")
        if key.strip() not in facet_keys:
            facet_keys.append(key.strip())
    facets: dict[str, list[dict]] = {}
    with connection_factory() as conn:
        for key in facet_keys:
            filter_sql, filter_params = scope_sql(scope, source_ids, skip_key=key)
            rows = conn.execute(
                f"""SELECT COALESCE(s.metadata->>%s, '{NONE_VALUE}') AS value, count(*) AS cnt
                    FROM sources s WHERE s.deleted_at IS NULL{filter_sql}
                    GROUP BY 1 ORDER BY cnt DESC, 1""",
                (key, *filter_params),
            ).fetchall()
            facets[key] = [{"value": r[0], "count": r[1]} for r in rows]
        filter_sql, filter_params = scope_sql(scope, source_ids)
        row = conn.execute(
            f"""SELECT min(d), max(d), count(*) FILTER (WHERE d IS NOT NULL),
                       count(*) FILTER (WHERE d IS NULL)
                FROM (SELECT CASE WHEN s.metadata->>'{DATE_KEY}' ~ %s
                                  THEN s.metadata->>'{DATE_KEY}' END AS d
                      FROM sources s WHERE s.deleted_at IS NULL{filter_sql}) x""",
            (_ISO_DATE_SQL, *filter_params),
        ).fetchone()
    date_range = {
        "min": row[0] if row else None,
        "max": row[1] if row else None,
        "dated": int(row[2] or 0) if row else 0,
        "undated": int(row[3] or 0) if row else 0,
    }
    return {"facets": facets, "date_range": date_range}


def list_recent_sources(
    *,
    limit: int = DEFAULT_PAGE_SIZE,
    offset: int = 0,
    metadata_filters: list[tuple[str, str]] | None = None,
    q: str | None = None,
    filters: dict | None = None,
    source_ids: list[str] | None = None,
    connection_factory: Callable = get_connection,
) -> dict:
    """Newest sources first, optionally narrowed by ``filters`` / ``source_ids`` / ``q``.

    ``metadata_filters`` is the older ``(key, value)`` list form of ``filters``; both
    may be given and are merged. Returns ``sources``, the ``total`` that match and
    the page that was asked for.
    """
    _validate_page(limit, offset)
    scope = merge_filters(filters, _legacy_filters(metadata_filters))
    filter_sql, params = scope_sql(scope, source_ids)
    where_sql = "s.deleted_at IS NULL" + filter_sql
    if q:
        if ":" in q:
            meta_key, _, raw_value = q.partition(":")
            meta_key = meta_key.strip()
            term = f"%{raw_value.strip()}%"
            where_sql += " AND s.metadata->>%s ILIKE %s"
            params.extend([meta_key, term])
        else:
            term = f"%{q.strip()}%"
            where_sql += (
                " AND (s.name ILIKE %s OR s.file_name ILIKE %s"
                " OR EXISTS (SELECT 1 FROM jsonb_each_text(s.metadata) jt WHERE jt.value ILIKE %s))"
            )
            params.extend([term, term, term])

    with connection_factory() as conn:
        total_row = conn.execute(
            f"SELECT COUNT(*) FROM sources s WHERE {where_sql}",
            tuple(params),
        ).fetchone()
        rows = conn.execute(
            f"""
            SELECT s.id, s.name, s.file_name, s.file_type, s.metadata, s.created_at
            FROM sources s
            WHERE {where_sql}
            ORDER BY s.created_at DESC, s.id
            LIMIT %s OFFSET %s
            """,
            (*params, limit, offset),
        ).fetchall()
        counts: dict[str, int] = {}
        if rows:
            counts = {
                str(r[0]): int(r[1] or 0)
                for r in conn.execute(
                    """
                    SELECT c.source_id, COUNT(DISTINCT ci.insight_id)
                    FROM chunks c JOIN chunk_insights ci ON ci.chunk_id = c.id
                    WHERE c.source_id = ANY(%s::uuid[]) AND c.deleted_at IS NULL
                    GROUP BY c.source_id
                    """,
                    ([str(r[0]) for r in rows],),
                ).fetchall()
            }

    return {
        "sources": [
            {
                "source_id": str(row[0]),
                "name": row[1],
                "file_name": row[2],
                "file_type": row[3],
                "metadata": row[4] or {},
                "created_at": row[5],
                "insight_count": counts.get(str(row[0]), 0),
            }
            for row in rows
        ],
        "total": int(total_row[0] or 0) if total_row else 0,
        "limit": limit,
        "offset": offset,
    }


def list_chunks(
    *,
    filters: dict | None = None,
    source_ids: list[str] | None = None,
    limit: int = DEFAULT_PAGE_SIZE,
    offset: int = 0,
    connection_factory: Callable = get_connection,
) -> dict:
    """Page through the searchable chunks of the sources in scope.

    Newest sources first, each source's chunks in reading order. The scope is the
    one search uses, so ``total`` is the pool a filtered search draws from.
    """
    _validate_page(limit, offset)
    filter_sql, params = scope_sql(filters, source_ids)
    from_sql = (
        "FROM chunks c JOIN sources s ON s.id = c.source_id JOIN jobs j ON j.id = c.job_id "
        f"WHERE {_COMPLETED_CHUNKS}{filter_sql}"
    )
    with connection_factory() as conn:
        total_row = conn.execute(f"SELECT COUNT(*) {from_sql}", tuple(params)).fetchone()
        rows = conn.execute(
            f"""
            SELECT c.id, c.source_id, c.chunk_index, c.parent_chunk_id, c.token_count, c.content, s.metadata
            {from_sql}
            ORDER BY s.created_at DESC, s.id, c.chunk_index NULLS LAST, c.id
            LIMIT %s OFFSET %s
            """,
            (*params, limit, offset),
        ).fetchall()
    return {
        "chunks": [
            {
                "chunk_id": str(r[0]),
                "source_id": str(r[1]),
                "chunk_index": r[2],
                "parent_chunk_id": str(r[3]) if r[3] else None,
                "token_count": r[4],
                "content": r[5] or "",
                "source_metadata": r[6] or {},
            }
            for r in rows
        ],
        "total": int(total_row[0] or 0) if total_row else 0,
        "limit": limit,
        "offset": offset,
    }


def list_insights(
    *,
    filters: dict | None = None,
    source_ids: list[str] | None = None,
    limit: int = DEFAULT_PAGE_SIZE,
    offset: int = 0,
    connection_factory: Callable = get_connection,
) -> dict:
    """Page through the insights extracted from the sources in scope, newest first.

    An insight can come from several chunks and sources; each appears once, with
    the in-scope ``sources`` it was drawn from.
    """
    _validate_page(limit, offset)
    filter_sql, params = scope_sql(filters, source_ids)
    in_scope = (
        "FROM chunk_insights ci JOIN chunks c ON c.id = ci.chunk_id "
        "JOIN sources s ON s.id = c.source_id JOIN jobs j ON j.id = c.job_id "
        f"WHERE {_COMPLETED_CHUNKS}{filter_sql}"
    )
    with connection_factory() as conn:
        total_row = conn.execute(
            f"SELECT COUNT(*) FROM insights i WHERE EXISTS (SELECT 1 {in_scope} AND ci.insight_id = i.id)",
            tuple(params),
        ).fetchone()
        id_rows = conn.execute(
            f"""
            SELECT i.id FROM insights i
            WHERE EXISTS (SELECT 1 {in_scope} AND ci.insight_id = i.id)
            ORDER BY i.created_at DESC, i.id
            LIMIT %s OFFSET %s
            """,
            (*params, limit, offset),
        ).fetchall()
        ids = [str(r[0]) for r in id_rows]
        detail_rows = []
        if ids:
            detail_rows = conn.execute(
                f"""
                SELECT i.id, i.content, i.created_at, ci.topics, c.id, c.chunk_index, s.id, s.metadata
                FROM insights i
                JOIN chunk_insights ci ON ci.insight_id = i.id
                JOIN chunks c ON c.id = ci.chunk_id
                JOIN sources s ON s.id = c.source_id
                JOIN jobs j ON j.id = c.job_id
                WHERE i.id = ANY(%s::uuid[]) AND {_COMPLETED_CHUNKS}{filter_sql}
                ORDER BY s.created_at DESC, s.id, c.chunk_index NULLS LAST, c.id
                """,
                (ids, *params),
            ).fetchall()

    by_id: dict[str, dict] = {}
    for r in detail_rows:
        item = by_id.setdefault(
            str(r[0]),
            {"insight_id": str(r[0]), "insight": r[1] or "", "created_at": r[2], "topics": [], "sources": []},
        )
        for topic in r[3] or []:
            if topic not in item["topics"]:
                item["topics"].append(topic)
        item["sources"].append(
            {
                "source_id": str(r[6]),
                "chunk_id": str(r[4]),
                "chunk_index": r[5],
                "source_metadata": r[7] or {},
            }
        )
    return {
        "insights": [by_id[i] for i in ids if i in by_id],
        "total": int(total_row[0] or 0) if total_row else 0,
        "limit": limit,
        "offset": offset,
    }


def list_source_insights(
    source_id: str,
    *,
    connection_factory: Callable = get_connection,
) -> list[dict]:
    with connection_factory() as conn:
        rows = conn.execute(
            """
            SELECT i.id, i.content, ci.topics, c.id, c.chunk_index, c.content
            FROM chunks c
            JOIN chunk_insights ci ON ci.chunk_id = c.id
            JOIN insights i ON i.id = ci.insight_id
            WHERE c.source_id = %s AND c.deleted_at IS NULL
            ORDER BY c.chunk_index NULLS LAST, i.created_at, i.id
            """,
            (source_id,),
        ).fetchall()

    return [
        {
            "insight_id": str(row[0]),
            "insight": row[1] or "",
            "topics": list(row[2] or []),
            "chunk_id": str(row[3]),
            "chunk_index": row[4],
            "chunk_preview": _preview(row[5] or ""),
        }
        for row in rows
    ]


def _preview(content: str, *, max_length: int = 180) -> str:
    normalized = " ".join(content.split())
    if len(normalized) <= max_length:
        return normalized
    return normalized[: max_length - 1].rstrip() + "…"
