from fastapi import APIRouter, Depends, Query

from rag.api.schemas import ChunkListResponse
from rag.api.scope import Scope, run_listing, scope_params
from rag.sources import list_chunks

router = APIRouter(prefix="/api/chunks", tags=["chunks"])


@router.get("", response_model=ChunkListResponse)
def get_chunks(
    limit: int = Query(default=20, gt=0, le=100),
    offset: int = Query(default=0, ge=0),
    scope: Scope = Depends(scope_params),
) -> ChunkListResponse:
    """Page through the searchable chunks of the sources matching the filters (newest source first)."""
    result = run_listing(
        lambda: list_chunks(
            filters=scope.filters, source_ids=scope.source_ids or None, limit=limit, offset=offset
        )
    )
    return ChunkListResponse(**result)
