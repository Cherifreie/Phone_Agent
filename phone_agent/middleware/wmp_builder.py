"""First-turn natural language context builder."""

from __future__ import annotations

from phone_agent.memory.preference_rules import split_memory_fragments


def build_first_turn_context(
    raw_query: str,
    plan_steps: list[str],
    profile_items: list[dict[str, str]],
    max_profile_chars: int = 600,
    plan_text: str | None = None,
) -> str:
    """Build a lightweight first-turn payload for the first ReAct turn."""

    plan_section = _build_plan_section(plan_steps, plan_text=plan_text)
    prefer_block = _build_preference_block(profile_items, max_profile_chars=max_profile_chars)

    return "\n".join(
        [
            plan_section,
            "<prefer>",
            prefer_block,
            "</prefer>",
            "<request>",
            raw_query,
            "</request>",
        ]
    )


def _build_plan_section(plan_steps: list[str], plan_text: str | None = None) -> str:
    if plan_text and plan_text.strip():
        text = plan_text.strip()
        if "<plan>" in text or "</plan>" in text:
            return text
        return "\n".join(["<plan>", text, "</plan>"])

    if not plan_steps:
        plan_block = "1. 继续根据当前任务目标推进"
    else:
        plan_block = "\n".join(f"{index}. {step}" for index, step in enumerate(plan_steps, start=1))
    return "\n".join(["<plan>", plan_block, "</plan>"])


def _build_preference_block(
    profile_items: list[dict[str, str]],
    max_profile_chars: int,
) -> str:
    if not profile_items:
        return ""

    remaining = max_profile_chars
    active_preferences: list[str] = []

    for profile in profile_items:
        text = profile["profile_text"].strip()
        if not text or remaining <= 4:
            continue
        if len(text) > remaining:
            text = text[: max(remaining - 3, 1)].rstrip() + "..."

        fragments = [fragment for fragment in split_memory_fragments(text) if fragment]
        for fragment in fragments or [text]:
            if fragment not in active_preferences:
                active_preferences.append(fragment)
        remaining -= len(text)

    return "\n".join(active_preferences)
