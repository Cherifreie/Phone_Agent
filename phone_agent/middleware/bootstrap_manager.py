"""Bootstrap first-turn enhancement before the ReAct loop starts."""

from __future__ import annotations

from phone_agent.compiler.planner_client import PlannerClient
from phone_agent.memory.repository import MemoryRepository
from phone_agent.memory.preference_rules import filter_injected_profiles
from phone_agent.middleware.preference_center import PreferenceCenter
from phone_agent.middleware.schemas import PreparedFirstTurn
from phone_agent.middleware.task_compiler import FirstTurnTaskCompiler
from phone_agent.middleware.wmp_builder import build_first_turn_context


class FirstTurnBootstrapManager:
    """Orchestrate compile -> retrieve -> build for the first user turn."""

    def __init__(
        self,
        repository: MemoryRepository,
        max_profile_chars: int = 600,
        planner_client: PlannerClient | None = None,
    ):
        self.compiler = FirstTurnTaskCompiler()
        self.preference_center = PreferenceCenter(repository)
        self.max_profile_chars = max_profile_chars
        self.planner_client = planner_client

    def prepare(
        self,
        raw_query: str,
        app_hint: str | None = None,
    ) -> PreparedFirstTurn:
        compiled_task = self.compiler.compile(raw_query=raw_query, app_hint=app_hint)
        rule_plan_steps = [str(item) for item in compiled_task.get("plan_steps", [])]
        final_plan_text: str | None = None
        raw_profiles = self.preference_center.retrieve_memory(
            retrieval_hints=list(compiled_task["retrieval_hints"]),
        )
        profiles = filter_injected_profiles(raw_profiles)
        planner_raw_output: str | None = None
        if self.planner_client:
            try:
                planner_result = self.planner_client.plan(
                    raw_query=raw_query,
                    preference_texts=[profile["profile_text"] for profile in profiles],
                    fallback_plan=rule_plan_steps,
                )
                compiled_task["planner_source"] = planner_result.source
                planner_raw_output = planner_result.raw_content
                final_plan_text = planner_result.plan_text
            except Exception:
                compiled_task["planner_source"] = "rule"
        first_turn_context = build_first_turn_context(
            raw_query=raw_query,
            plan_steps=[str(item) for item in compiled_task.get("plan_steps", [])],
            profile_items=profiles,
            max_profile_chars=self.max_profile_chars,
            plan_text=final_plan_text,
        )
        return PreparedFirstTurn(
            compiled_task=compiled_task,
            profiles=profiles,
            first_turn_context=first_turn_context,
            rule_plan_steps=rule_plan_steps,
            final_plan_steps=[str(item) for item in compiled_task.get("plan_steps", [])],
            final_plan_text=final_plan_text,
            planner_raw_output=planner_raw_output,
        )
