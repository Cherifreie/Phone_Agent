"""Shared dataclasses for first-turn enhancement flow."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PreparedFirstTurn:
    """Compiled first-turn context and related metadata."""

    compiled_task: dict[str, object]
    profiles: list[dict[str, str]]
    first_turn_context: str
    rule_plan_steps: list[str]
    final_plan_steps: list[str]
    final_plan_text: str | None = None
    planner_raw_output: str | None = None
