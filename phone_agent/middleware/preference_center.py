"""Preference retrieval and rebuild helpers."""

from __future__ import annotations

from phone_agent.memory.repository import MemoryRepository


class PreferenceCenter:
    """High-level preference operations backed by MemoryRepository."""

    def __init__(self, repository: MemoryRepository):
        self.repository = repository

    def retrieve_memory(self, retrieval_hints: list[str]) -> list[dict[str, str]]:
        return self.repository.retrieve_memory(retrieval_hints=retrieval_hints)

    def upsert_memory(
        self,
        memory_key: str,
        task_type: str,
        profile_text: str,
        app: str | None = None,
    ) -> None:
        self.repository.upsert_memory(
            memory_key=memory_key,
            task_type=task_type,
            profile_text=profile_text,
            app=app,
        )

    def rebuild_profile_from_logs(
        self,
        task_type: str,
        limit: int = 5,
    ) -> dict[str, str]:
        return self.repository.rebuild_profile_from_logs(task_type=task_type, limit=limit)
