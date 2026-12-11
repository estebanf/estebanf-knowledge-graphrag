from fastapi import APIRouter, Depends, Query

from rag.api.schemas import InsightListResponse
from rag.api.scope import Scope, run_listing, scope_params
from rag.sources import list_insights

router = APIRouter(prefix="/api/insights", tags=["insights"])


@router.get("", response_model=InsightListResponse)
def get_insights(
    limit: int = Query(default=20, gt=0, le=100),
    offset: int = Query(default=0, ge=0),
    scope: Scope = Depends(scope_params),
) -> InsightListResponse:
    """Page through the insights extracted from the sources matching the filters (newest insight first)."""
    result = run_listing(
        lambda: list_insights(
            filters=scope.filters, source_ids=scope.source_ids or None, limit=limit, offset=offset
        )
    )
    return InsightListResponse(**result)
