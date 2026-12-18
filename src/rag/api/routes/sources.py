from pathlib import Path
from datetime import date
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator
from psycopg.types.json import Jsonb

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse

from rag.api.schemas import SourceDetail, SourceInsightsResponse, SourceListResponse
from rag.api.scope import Scope, run_listing, scope_params
from rag.db import get_connection
from rag.graph_db import get_graph_driver
from rag.ingestion import _write_audit_log, delete_source_artifacts
from rag.sources import (
    get_metadata_facets,
    get_source_detail,
    list_recent_sources,
    list_source_insights,
    truncate_source_detail,
)
from rag.storage import delete_stored_file


router = APIRouter(prefix="/api/sources", tags=["sources"])


class SourceMetadataUpdate(BaseModel):
    metadata: dict[str, Any] = Field(description="Complete replacement metadata. Include every key to retain; omit a key to remove it.")
    expected_metadata: dict[str, Any] | None = Field(default=None, description="Previously loaded metadata. When supplied, reject a concurrent edit with HTTP 409.")
    name: str | None = Field(default=None, min_length=1, max_length=500, description="New stored source name. Omit to leave the name unchanged. The display title is metadata.title.")
    expected_name: str | None = Field(default=None, description="Previously loaded source name, including null. When supplied, reject a concurrent rename with HTTP 409.")

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Source name cannot be blank")
        return value.strip() if value is not None else None

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value: dict) -> dict:
        for key in value:
            if not key.strip() or key != key.strip() or len(key) > 128:
                raise ValueError("Metadata keys must be nonempty, trimmed, and at most 128 characters")
        if "date" in value:
            raw = value["date"]
            if not isinstance(raw, str) or len(raw) != 10:
                raise ValueError("date must use YYYY-MM-DD")
            try:
                if date.fromisoformat(raw).isoformat() != raw:
                    raise ValueError
            except ValueError as exc:
                raise ValueError("date must be a valid YYYY-MM-DD date") from exc
        return value


class BulkMetadataUpdate(BaseModel):
    source_ids: list[UUID] = Field(min_length=1, max_length=500, description="Explicit source selection (up to 500 sources).")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Fields to add or replace on every selected source. Other fields remain unchanged.")
    remove_keys: list[str] = Field(default_factory=list, description="Fields to remove from every selected source.")

    @model_validator(mode="after")
    def validate_changes(self):
        SourceMetadataUpdate.validate_metadata(self.metadata)
        SourceMetadataUpdate.validate_metadata({key: "2000-01-01" for key in self.remove_keys})
        if not self.metadata and not self.remove_keys:
            raise ValueError("Specify at least one field to set or remove")
        if self.metadata.keys() & set(self.remove_keys):
            raise ValueError("A field cannot be both set and removed")
        return self


@router.get("/metadata-fields")
def metadata_fields() -> dict:
    """All metadata field names present on active sources, including custom fields."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT field FROM sources s CROSS JOIN LATERAL "
            "jsonb_object_keys(s.metadata) AS field WHERE s.deleted_at IS NULL ORDER BY field"
        ).fetchall()
    return {"fields": [row[0] for row in rows]}


@router.get("/metadata-values")
def metadata_values(
    key: str = Query(min_length=1, max_length=128, description="Metadata field to autocomplete."),
    q: str = Query(default="", max_length=500, description="Case-insensitive literal substring of a metadata value."),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict:
    """Suggest existing metadata values without loading the full value catalog."""
    pattern = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT s.metadata->>%s AS value, count(*) AS count FROM sources s "
            "WHERE s.deleted_at IS NULL AND s.metadata->>%s ILIKE %s "
            "GROUP BY 1 ORDER BY count DESC, value LIMIT %s",
            (key, key, pattern, limit),
        ).fetchall()
    return {"values": [{"value": row[0], "count": row[1]} for row in rows]}


@router.patch("/metadata")
def bulk_update_metadata(payload: BulkMetadataUpdate) -> dict:
    """Atomically patch chosen metadata fields on a selection of active sources."""
    ids = sorted(set(payload.source_ids))
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, metadata FROM sources WHERE id = ANY(%s) AND deleted_at IS NULL "
            "ORDER BY id FOR UPDATE", (ids,),
        ).fetchall()
        if len(rows) != len(ids):
            raise HTTPException(status_code=409, detail="Some selected sources were removed. No metadata was changed. Refresh your selection.")
        for source_id, previous in rows:
            metadata = {k: v for k, v in (previous or {}).items() if k not in payload.remove_keys}
            metadata.update(payload.metadata)
            conn.execute("UPDATE sources SET metadata = %s WHERE id = %s", (Jsonb(metadata), source_id))
            _write_audit_log(conn, "source_metadata_updated", "source", str(source_id), {
                "keys": list(payload.metadata), "removed_keys": payload.remove_keys, "bulk": True,
            })
        conn.commit()
    return {"updated": len(ids), "source_ids": [str(id) for id in ids]}


@router.patch("/{source_id}/metadata", response_model=SourceDetail)
def update_source_metadata(source_id: str, payload: SourceMetadataUpdate) -> SourceDetail:
    """Edit or add source metadata without re-ingesting the document."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT metadata, name FROM sources WHERE id = %s AND deleted_at IS NULL FOR UPDATE",
            (source_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Source not found")
        previous = row[0] or {}
        if payload.expected_metadata is not None and payload.expected_metadata != previous:
            raise HTTPException(status_code=409, detail="Metadata changed since you opened it. Reload the source before saving.")
        if "expected_name" in payload.model_fields_set and payload.expected_name != row[1]:
            raise HTTPException(status_code=409, detail="Source name changed since you opened it. Reload the source before saving.")
        updated = conn.execute(
            "UPDATE sources SET metadata = %s, name = CASE WHEN %s THEN %s ELSE name END WHERE id = %s "
            "RETURNING id, name, file_name, file_type, storage_path, metadata, markdown_content",
            (Jsonb(payload.metadata), payload.name is not None, payload.name, source_id),
        ).fetchone()
        _write_audit_log(conn, "source_metadata_updated", "source", source_id, {"keys": list(payload.metadata), "renamed": payload.name is not None})
        conn.commit()
    # Return the snapshot written under the lock. Re-reading after commit could
    # return a subsequent editor's metadata and defeat the client's next check.
    return SourceDetail(
        source_id=str(updated[0]), name=updated[1], file_name=updated[2],
        file_type=updated[3], storage_path=updated[4] or "",
        metadata=updated[5] or {}, markdown_content=updated[6] or "",
    )


@router.get("/facets")
def get_facets(
    key: list[str] = Query(
        default_factory=list,
        description="Metadata keys to list values for (repeatable). Default: kind, source, domain, author, show, substack, publisher.",
    ),
    scope: Scope = Depends(scope_params),
) -> dict:
    """Which metadata values can be filtered on, with source counts and the date range.

    With selections each key is counted against the other keys' selections, so
    choosing ``filter=kind:youtube`` leaves only YouTube channels under ``source``.
    """
    return run_listing(
        lambda: get_metadata_facets(
            scope.filters, source_ids=scope.source_ids or None, keys=key or None
        )
    )


@router.get("", response_model=SourceListResponse)
def get_sources(
    limit: int = Query(default=20, gt=0, le=100),
    offset: int = Query(default=0, ge=0),
    q: str | None = Query(default=None),
    scope: Scope = Depends(scope_params),
) -> SourceListResponse:
    """Page through sources, newest first, narrowed by metadata filters, date range, ids or text."""
    result = run_listing(
        lambda: list_recent_sources(
            limit=limit,
            offset=offset,
            filters=scope.filters,
            source_ids=scope.source_ids or None,
            q=q,
        )
    )
    return SourceListResponse(
        sources=result["sources"],
        total=result["total"],
        limit=limit,
        offset=offset,
    )


@router.get("/{source_id}", response_model=SourceDetail)
def get_source(
    source_id: str,
    max_chars: int | None = Query(default=None, ge=1, description="Cut the markdown to this many characters."),
) -> SourceDetail:
    detail = get_source_detail(source_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Source not found")
    return SourceDetail(**truncate_source_detail(detail, max_chars))


@router.get("/{source_id}/insights", response_model=SourceInsightsResponse)
def get_source_insights(source_id: str) -> SourceInsightsResponse:
    return SourceInsightsResponse(insights=list_source_insights(source_id))


@router.get("/{source_id}/download")
def download_source(source_id: str) -> FileResponse:
    detail = get_source_detail(source_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Source not found")

    stored_path = Path(detail["storage_path"])
    # Relative paths stored by local ingestion resolve against CWD. Inside a
    # container CWD is /app but the volume is mounted at /; try the absolute
    # form as a fallback so both environments work.
    if not stored_path.is_absolute() and not stored_path.exists():
        stored_path = Path("/") / stored_path
    if not stored_path.exists():
        raise HTTPException(status_code=404, detail="Stored file not found")

    return FileResponse(
        path=stored_path,
        media_type=detail.get("file_type") or "application/octet-stream",
        filename=detail.get("file_name") or stored_path.name,
    )


@router.delete("/{source_id}")
def delete_source(source_id: str, hard: bool = Query(default=False)) -> dict:
    """Soft- or hard-delete a source."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT storage_path FROM sources WHERE id = %s AND deleted_at IS NULL",
            (source_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"source not found: {source_id}")

        if hard:
            with get_graph_driver() as driver:
                delete_source_artifacts(conn, driver, source_id)
        else:
            conn.execute(
                "UPDATE sources SET deleted_at = now() WHERE id = %s",
                (source_id,),
            )
        _write_audit_log(
            conn,
            "source_hard_deleted" if hard else "source_soft_deleted",
            "source",
            source_id,
            {"hard": hard},
        )
        conn.commit()

    if hard:
        delete_stored_file(source_id)
    return {"source_id": source_id, "hard": hard}
