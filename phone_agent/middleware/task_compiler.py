"""Wrapper around the rule-based task compiler."""

from __future__ import annotations

from phone_agent.compiler import compile_task


class FirstTurnTaskCompiler:
    """Provide a stable object-oriented wrapper for task compilation."""

    def compile(
        self,
        raw_query: str,
        app_hint: str | None = None,
    ) -> dict[str, object]:
        return compile_task(raw_query=raw_query, app_hint=app_hint)
