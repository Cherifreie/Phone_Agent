"""Execution-state governance contracts for long-chain ReAct runs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ExecutionSnapshot:
    """Compact snapshot of the current execution state."""

    step_count: int
    current_app: str
    task_type: str
    task_summary: str
    raw_query: str
    missing_info: list[str] = field(default_factory=list)
    recent_actions: list[str] = field(default_factory=list)


class ExecutionGovernor:
    """Interface for producing low-entropy execution context."""

    def build_context(self, snapshot: ExecutionSnapshot) -> str:
        raise NotImplementedError
