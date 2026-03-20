"""Rules for turning raw memory text into injection-friendly preference snippets."""

from __future__ import annotations

import re


_FRAGMENT_SPLIT_RE = re.compile(r"[，,；;。！？!?]\s*")
_SPACE_RE = re.compile(r"\s+")
_RULE_LIKE_KEYWORD_GROUPS: tuple[tuple[str, ...], ...] = (
    ("高风险", "确认"),
    ("支付", "确认"),
    ("付款", "确认"),
    ("下单", "确认"),
    ("发送", "确认"),
    ("删除", "确认"),
    ("提交", "确认"),
)


def normalize_memory_text(text: str) -> str:
    """Normalize whitespace and trailing punctuation for stored memory text."""

    normalized = _SPACE_RE.sub(" ", text.strip())
    return normalized.strip("；;。,.， ")


def is_system_rule_like_memory(text: str) -> bool:
    """Whether a memory fragment overlaps with system-level execution rules."""

    normalized = normalize_memory_text(text)
    if not normalized:
        return False
    return any(all(keyword in normalized for keyword in group) for group in _RULE_LIKE_KEYWORD_GROUPS)


def split_memory_fragments(text: str) -> list[str]:
    """Split free-form memory text into stable preference fragments."""

    normalized = normalize_memory_text(text)
    if not normalized:
        return []
    return [
        fragment
        for fragment in (normalize_memory_text(chunk) for chunk in _FRAGMENT_SPLIT_RE.split(normalized))
        if fragment
    ]


def filter_memory_text(text: str) -> str:
    """Remove rule-like fragments and keep only user-specific preference content."""

    kept = [fragment for fragment in split_memory_fragments(text) if not is_system_rule_like_memory(fragment)]
    return "；".join(kept)


def filter_injected_profiles(profiles: list[dict[str, str]]) -> list[dict[str, str]]:
    """Normalize and filter raw profiles before they are injected into the first turn."""

    filtered: list[dict[str, str]] = []
    seen: set[str] = set()

    for profile in profiles:
        text = filter_memory_text(profile.get("profile_text", ""))
        if not text or text in seen:
            continue
        seen.add(text)
        filtered.append(
            {
                "memory_key": profile["memory_key"],
                "profile_text": text,
            }
        )

    return filtered


def select_stable_preference_fragments(summaries: list[str], limit: int = 3) -> list[str]:
    """Extract reusable, non-rule-like preference fragments from task summaries."""

    ordered: list[str] = []
    seen: set[str] = set()

    for summary in summaries:
        for fragment in split_memory_fragments(summary):
            if len(fragment) < 6 or is_system_rule_like_memory(fragment) or fragment in seen:
                continue
            seen.add(fragment)
            ordered.append(fragment)
            if len(ordered) == limit:
                return ordered

    return ordered
