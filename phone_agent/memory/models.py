"""Data models for preference memory and task logs."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class MemoryProfile:
    """A stable preference profile for a task domain."""

    memory_key: str
    task_type: str
    profile_text: str
    app: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class TaskLogRecord:
    """A lightweight task execution log used for offline profile rebuilds."""

    task_id: str
    task_type: str
    raw_query: str
    task_summary: str
    trajectory_summary: str
    result_summary: str
    created_at: str
    app: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
