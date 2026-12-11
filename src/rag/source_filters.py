"""Source metadata filters shared by search, retrieve, community scope and answers.

A filter is a mapping of metadata key to value:

* ``{"kind": "youtube"}``: exact match (the original form).
* ``{"source": ["Nate B Jones", "Latent Space"]}``: any of the values (OR).
* ``{"source": "(none)"}``: sources that have no value for the key (this is how
  the facet listing shows them; it can be mixed into a list).
* Different keys combine with AND.
* ``date_from`` / ``date_to``: inclusive ``YYYY-MM-DD`` bounds on the ``date``
  metadata key. Sources without a valid ``date`` never match when either bound
  is set.

``date_from``/``date_to`` are reserved: they are never read as metadata keys.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Mapping

DATE_KEY = "date"
DATE_FROM = "date_from"
DATE_TO = "date_to"
RESERVED_KEYS = (DATE_FROM, DATE_TO)
NONE_VALUE = "(none)"

# Stored dates are strict YYYY-MM-DD strings, so string comparison orders them.
# The regex guard keeps a malformed stored value from matching a range.
_ISO_DATE_SQL = r"^\d{4}-\d{2}-\d{2}$"


def _check_date(key: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"filter {key!r} must be a YYYY-MM-DD string")
    text = value.strip()
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            raise ValueError
        date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"filter {key!r} must be a valid YYYY-MM-DD date, got {value!r}") from None
    return text


def normalize_filters(filters: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate ``filters`` and return it with every plain key mapped to a list.

    Raises ``ValueError`` for an empty key, an empty list, a non-string value, a
    malformed or inverted date range.
    """
    result: dict[str, Any] = {}
    for key, value in (filters or {}).items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("filter keys must be non-empty strings")
        key = key.strip()
        if key in RESERVED_KEYS:
            result[key] = _check_date(key, value)
            continue
        values = [value] if isinstance(value, str) else list(value) if isinstance(value, (list, tuple)) else None
        if values is None or not all(isinstance(v, str) for v in values):
            raise ValueError(f"filter {key!r} must be a string or a list of strings")
        if not values:
            raise ValueError(f"filter {key!r} has an empty list of values")
        result[key] = values
    if DATE_FROM in result and DATE_TO in result and result[DATE_FROM] > result[DATE_TO]:
        raise ValueError(f"filter {DATE_FROM!r} ({result[DATE_FROM]}) is after {DATE_TO!r} ({result[DATE_TO]})")
    return result


def has_filters(filters: Mapping[str, Any] | None) -> bool:
    return bool(filters)


def source_filter_conditions(
    filters: Mapping[str, Any] | None,
    *,
    alias: str = "s",
) -> tuple[list[str], list[object]]:
    """SQL conditions (and parameters) restricting ``<alias>.metadata`` by ``filters``."""
    normalized = normalize_filters(filters)
    conditions: list[str] = []
    params: list[object] = []
    for key, value in normalized.items():
        if key in RESERVED_KEYS:
            continue
        explicit = [v for v in value if v != NONE_VALUE]
        clauses: list[str] = []
        clause_params: list[object] = []
        if len(explicit) == 1:
            clauses.append(f"{alias}.metadata ->> %s = %s")
            clause_params.extend([key, explicit[0]])
        elif explicit:
            clauses.append(f"{alias}.metadata ->> %s = ANY(%s)")
            clause_params.extend([key, explicit])
        if NONE_VALUE in value:
            clauses.append(f"({alias}.metadata ->> %s) IS NULL")
            clause_params.append(key)
        conditions.append(clauses[0] if len(clauses) == 1 else "(" + " OR ".join(clauses) + ")")
        params.extend(clause_params)
    for key, operator in ((DATE_FROM, ">="), (DATE_TO, "<=")):
        if key in normalized:
            conditions.append(f"{alias}.metadata ->> '{DATE_KEY}' ~ %s")
            conditions.append(f"{alias}.metadata ->> '{DATE_KEY}' {operator} %s")
            params.extend([_ISO_DATE_SQL, normalized[key]])
    return conditions, params


def merge_filters(*maps: Mapping[str, Any] | None) -> dict[str, Any]:
    """Combine filter maps: values of one key are unioned, date bounds take the last one given."""
    merged: dict[str, Any] = {}
    for current in maps:
        for key, value in normalize_filters(current).items():
            if key in RESERVED_KEYS:
                merged[key] = value
            else:
                seen = merged.setdefault(key, [])
                seen.extend(v for v in value if v not in seen)
    return merged


def filters_from_pairs(
    items: list[str] | None,
    *,
    separator: str = ":",
    strict: bool = True,
    date_from: str | None = None,
    date_to: str | None = None,
) -> dict[str, Any]:
    """Build a filter map from ``key<sep>value`` strings plus optional date bounds.

    Splitting happens on the first separator only, so values may contain it
    ("The AI Daily Brief: Artificial Intelligence News"). A repeated key becomes
    a list of alternatives. With ``strict=False`` malformed items are skipped.
    """
    grouped: dict[str, list[str]] = {}
    for item in items or []:
        key, found, value = item.partition(separator)
        key, value = key.strip(), value.strip()
        if not found or not key or not value:
            if strict:
                raise ValueError(f"filter {item!r} must look like key{separator}value")
            continue
        grouped.setdefault(key, []).append(value)
    filters: dict[str, Any] = {k: v[0] if len(v) == 1 else v for k, v in grouped.items()}
    if date_from:
        filters[DATE_FROM] = date_from
    if date_to:
        filters[DATE_TO] = date_to
    return normalize_filters(filters)
