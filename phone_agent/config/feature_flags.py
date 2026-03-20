"""Feature flags for incremental middleware rollout."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "off", "no"}


@dataclass(slots=True)
class FeatureFlags:
    """Runtime toggles for first-turn enhancement and logging."""

    enable_first_turn_enhancement: bool = True
    enable_task_logging: bool = True
    enable_execution_governor: bool = True

    @classmethod
    def from_env(cls) -> "FeatureFlags":
        return cls(
            enable_first_turn_enhancement=_env_bool("PHONE_AGENT_ENABLE_FIRST_TURN_ENHANCEMENT", True),
            enable_task_logging=_env_bool("PHONE_AGENT_ENABLE_TASK_LOGGING", True),
            enable_execution_governor=_env_bool("PHONE_AGENT_ENABLE_EXECUTION_GOVERNOR", True),
        )
