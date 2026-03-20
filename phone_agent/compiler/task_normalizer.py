"""Utilities for normalizing free-form user requests."""

from __future__ import annotations

import re


_SPACE_RE = re.compile(r"\s+")


def normalize_query(raw_query: str | None) -> str:
    """Normalize user input for rule-based task compilation."""
    if raw_query is None:
        return ""

    normalized = raw_query.strip().lower()
    normalized = _SPACE_RE.sub("", normalized)
    return normalized
