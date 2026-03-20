"""Mappings between task types and profile retrieval hints."""

from __future__ import annotations

from collections.abc import Sequence


def retrieval_hints_for_task_type(task_type: str) -> list[str]:
    """Return stable memory keys for a task type."""
    if task_type == "agent":
        return ["agent.profile"]
    return [f"{task_type}.profile", "agent.profile"]


def dedupe_hints(hints: Sequence[str]) -> list[str]:
    """Preserve order while removing duplicate retrieval hints."""
    seen: set[str] = set()
    ordered: list[str] = []
    for hint in hints:
        if hint not in seen:
            seen.add(hint)
            ordered.append(hint)
    return ordered
