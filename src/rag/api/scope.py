"""Shared query parameters for every endpoint that lists or counts sources by metadata.

``filter=key:value`` (repeat a key to match any of its values), ``date_from`` /
``date_to`` (inclusive ``YYYY-MM-DD``) and ``source_id`` are the same options the
CLI and the MCP tools take. ``metadata=key:value`` is the older spelling of
``filter`` and is still accepted (malformed entries are ignored there).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, TypeVar

from fastapi import HTTPException, Query

from rag.source_filters import filters_from_pairs, merge_filters

T = TypeVar("T")


@dataclass
class Scope:
    filters: dict
    source_ids: list[str]


def scope_params(
    filter: list[str] = Query(
        default_factory=list,
        description="Metadata filter key:value. Repeat a key to match any of its values; different keys are AND-ed. "
        "Use (none) as the value for sources without the key.",
    ),
    metadata: list[str] = Query(default_factory=list, description="Older spelling of filter."),
    date_from: str | None = Query(default=None, description="Only sources dated on or after YYYY-MM-DD."),
    date_to: str | None = Query(default=None, description="Only sources dated on or before YYYY-MM-DD."),
    source_id: list[str] = Query(default_factory=list, description="Restrict to these source UUIDs."),
) -> Scope:
    try:
        filters = merge_filters(
            filters_from_pairs(metadata, strict=False),
            filters_from_pairs(filter, date_from=date_from, date_to=date_to),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Scope(filters=filters, source_ids=source_id)


def run_listing(call: Callable[[], T]) -> T:
    """Run a listing query, turning bad input (``ValueError``) into HTTP 422."""
    try:
        return call()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
