import json
from typing import Callable

from rag.db import get_connection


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


FACET_KEYS = ("kind", "author", "source", "domain")
FACET_NONE_VALUE = "(none)"


def metadata_filter_sql(
    metadata_filters: list[tuple[str, str]] | None,
    *,
    skip_key: str | None = None,
) -> tuple[str, list]:
    """SQL fragment (leading ``AND``) for faceted metadata filters on ``sources s``.

    Values of the same key are OR'd ("any of these channels"), different keys are
    AND'd ("youtube AND one of these channels"). ``skip_key`` leaves one key out,
    which is how a facet is counted against every selection except its own.
    The facet's ``(none)`` value matches sources that lack the key.
    """
    by_key: dict[str, list[str]] = {}
    for key, value in metadata_filters or []:
        if key == skip_key:
            continue
        by_key.setdefault(key, []).append(value)
    groups: list[str] = []
    params: list = []
    for key, values in by_key.items():
        clauses: list[str] = []
        for value in values:
            if value == FACET_NONE_VALUE:
                clauses.append("(s.metadata->>%s) IS NULL")
                params.append(key)
            else:
                clauses.append("s.metadata @> %s::jsonb")
                params.append(json.dumps({key: value}))
        groups.append(f"({' OR '.join(clauses)})")
    if not groups:
        return "", []
    return " AND " + " AND ".join(groups), params


def get_metadata_facets(
    metadata_filters: list[tuple[str, str]] | None = None,
    *,
    facet_keys: tuple[str, ...] = FACET_KEYS,
    connection_factory: Callable = get_connection,
) -> dict[str, list[dict]]:
    """Value counts per facet key, each counted against the other keys' selections."""
    result: dict[str, list[dict]] = {}
    with connection_factory() as conn:
        for key in facet_keys:
            filter_sql, filter_params = metadata_filter_sql(metadata_filters, skip_key=key)
            rows = conn.execute(
                f"""SELECT COALESCE(s.metadata->>%s, '{FACET_NONE_VALUE}') AS value, count(*) AS cnt
                    FROM sources s WHERE s.deleted_at IS NULL{filter_sql}
                    GROUP BY 1 ORDER BY cnt DESC""",
                (key, *filter_params),
            ).fetchall()
            result[key] = [{"value": r[0], "count": r[1]} for r in rows]
    return result


def list_recent_sources(
    *,
    limit: int = 20,
    offset: int = 0,
    metadata_filters: list[tuple[str, str]] | None = None,
    q: str | None = None,
    connection_factory: Callable = get_connection,
) -> dict:
    where_sql = "s.deleted_at IS NULL"
    filter_sql, params = metadata_filter_sql(metadata_filters)
    where_sql += filter_sql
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
            SELECT s.id, s.name, s.file_name, s.file_type, s.metadata, s.created_at,
                   COUNT(DISTINCT ci.insight_id) AS insight_count
            FROM sources s
            LEFT JOIN chunks c ON c.source_id = s.id AND c.deleted_at IS NULL
            LEFT JOIN chunk_insights ci ON ci.chunk_id = c.id
            WHERE {where_sql}
            GROUP BY s.id, s.name, s.file_name, s.file_type, s.metadata, s.created_at
            ORDER BY s.created_at DESC
            LIMIT %s
            OFFSET %s
            """,
            (*params, limit, offset),
        ).fetchall()

    return {
        "sources": [
            {
                "source_id": str(row[0]),
                "name": row[1],
                "file_name": row[2],
                "file_type": row[3],
                "metadata": row[4] or {},
                "created_at": row[5],
                "insight_count": int(row[6] or 0),
            }
            for row in rows
        ],
        "total": int(total_row[0] or 0) if total_row else 0,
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
