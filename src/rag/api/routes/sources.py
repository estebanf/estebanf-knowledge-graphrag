from pathlib import Path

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
