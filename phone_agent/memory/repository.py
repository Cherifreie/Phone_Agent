"""SQLite repository for single-user preference memory and task logs."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from phone_agent.compiler.preference_retriever import retrieval_hints_for_task_type
from phone_agent.memory.models import TaskLogRecord
from phone_agent.memory.preference_rules import select_stable_preference_fragments


class MemoryRepository:
    """Persist and retrieve single-user profiles and task logs in SQLite."""

    def __init__(self, db_path: str | Path = "phone_agent_data.sqlite3"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def init_schema(self) -> None:
        self._migrate_single_user_schema_if_needed()
        with self._connect() as connection:
            connection.executescript(
                """
                DROP TABLE IF EXISTS user_memory_legacy;
                DROP TABLE IF EXISTS task_log_legacy;
                DROP INDEX IF EXISTS uniq_user_memory;
                DROP INDEX IF EXISTS idx_task_log_user_task_type_created_at;
                DROP INDEX IF EXISTS idx_task_log_task_type_created_at;

                CREATE TABLE IF NOT EXISTS user_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_key TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    app TEXT,
                    profile_text TEXT NOT NULL
                );

                CREATE UNIQUE INDEX uniq_user_memory
                ON user_memory(memory_key);

                CREATE TABLE IF NOT EXISTS task_log (
                    task_id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    app TEXT,
                    raw_query TEXT NOT NULL,
                    task_summary TEXT NOT NULL,
                    trajectory_summary TEXT NOT NULL,
                    result_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX idx_task_log_task_type_created_at
                ON task_log(task_type, created_at DESC);
                """
            )

    def _migrate_single_user_schema_if_needed(self) -> None:
        with self._connect() as connection:
            user_memory_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(user_memory)").fetchall()
            }
            task_log_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(task_log)").fetchall()
            }

            if "user_id" not in user_memory_columns and "user_id" not in task_log_columns:
                return

            if "user_id" in user_memory_columns:
                connection.executescript(
                    """
                    DROP INDEX IF EXISTS uniq_user_memory;

                    ALTER TABLE user_memory RENAME TO user_memory_legacy;

                    CREATE TABLE user_memory (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        memory_key TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        app TEXT,
                        profile_text TEXT NOT NULL
                    );

                    CREATE UNIQUE INDEX uniq_user_memory
                    ON user_memory(memory_key);

                    INSERT INTO user_memory(memory_key, task_type, app, profile_text)
                    SELECT legacy.memory_key, legacy.task_type, legacy.app, legacy.profile_text
                    FROM user_memory_legacy AS legacy
                    INNER JOIN (
                        SELECT memory_key, MAX(id) AS max_id
                        FROM user_memory_legacy
                        GROUP BY memory_key
                    ) AS latest
                    ON legacy.id = latest.max_id
                    ORDER BY legacy.id ASC;

                    DROP TABLE user_memory_legacy;
                    """
                )

            if "user_id" in task_log_columns:
                connection.executescript(
                    """
                    DROP INDEX IF EXISTS idx_task_log_user_task_type_created_at;

                    ALTER TABLE task_log RENAME TO task_log_legacy;
                    DROP INDEX IF EXISTS idx_task_log_task_type_created_at;

                    CREATE TABLE task_log (
                        task_id TEXT PRIMARY KEY,
                        task_type TEXT NOT NULL,
                        app TEXT,
                        raw_query TEXT NOT NULL,
                        task_summary TEXT NOT NULL,
                        trajectory_summary TEXT NOT NULL,
                        result_summary TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX idx_task_log_task_type_created_at
                    ON task_log(task_type, created_at DESC);

                    INSERT INTO task_log(
                        task_id, task_type, app, raw_query, task_summary,
                        trajectory_summary, result_summary, created_at
                    )
                    SELECT
                        task_id, task_type, app, raw_query, task_summary,
                        trajectory_summary, result_summary, created_at
                    FROM task_log_legacy
                    ORDER BY created_at ASC;

                    DROP TABLE task_log_legacy;
                    """
                )

    def retrieve_memory(self, retrieval_hints: list[str]) -> list[dict[str, str]]:
        if not retrieval_hints:
            return []

        placeholders = ",".join("?" for _ in retrieval_hints)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT memory_key, task_type, app, profile_text
                FROM user_memory
                WHERE memory_key IN ({placeholders})
                """,
                retrieval_hints,
            ).fetchall()

        by_key = {row["memory_key"]: row for row in rows}
        ordered: list[dict[str, str]] = []
        for hint in retrieval_hints:
            row = by_key.get(hint)
            if row is None:
                continue
            ordered.append(
                {
                    "memory_key": row["memory_key"],
                    "profile_text": row["profile_text"],
                }
            )
        return ordered

    def upsert_memory(
        self,
        memory_key: str,
        task_type: str,
        profile_text: str,
        app: str | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO user_memory(memory_key, task_type, app, profile_text)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(memory_key) DO UPDATE SET
                    task_type = excluded.task_type,
                    app = excluded.app,
                    profile_text = excluded.profile_text
                """,
                (memory_key, task_type, app, profile_text),
            )

    def write_task_log(self, task_log: TaskLogRecord | dict[str, Any]) -> None:
        record = task_log if isinstance(task_log, dict) else task_log.to_dict()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO task_log(
                    task_id, task_type, app, raw_query, task_summary,
                    trajectory_summary, result_summary, created_at
                )
                VALUES (
                    :task_id, :task_type, :app, :raw_query, :task_summary,
                    :trajectory_summary, :result_summary, :created_at
                )
                """,
                record,
            )

    def list_task_logs(
        self,
        task_type: str,
        limit: int = 5,
    ) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT task_id, task_type, app, raw_query, task_summary,
                       trajectory_summary, result_summary, created_at
                FROM task_log
                WHERE task_type = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (task_type, limit),
            ).fetchall()

        return [dict(row) for row in rows]

    def rebuild_profile_from_logs(
        self,
        task_type: str,
        limit: int = 5,
    ) -> dict[str, str]:
        logs = self.list_task_logs(task_type, limit=limit)
        memory_key = retrieval_hints_for_task_type(task_type)[0]

        if len(logs) < 2:
            existing_profiles = self.retrieve_memory([memory_key])
            existing_text = existing_profiles[0]["profile_text"] if existing_profiles else ""
            return {
                "memory_key": memory_key,
                "profile_text": existing_text,
                "updated": False,
                "reason": "insufficient_logs",
            }

        summaries = [
            row["result_summary"].strip()
            for row in logs
            if row["result_summary"].strip()
        ]
        stable_patterns = select_stable_preference_fragments(summaries)
        if not stable_patterns:
            existing_profiles = self.retrieve_memory([memory_key])
            existing_text = existing_profiles[0]["profile_text"] if existing_profiles else ""
            return {
                "memory_key": memory_key,
                "profile_text": existing_text,
                "updated": False,
                "reason": "no_stable_patterns",
            }

        profile_text = "；".join(stable_patterns)

        self.upsert_memory(
            memory_key=memory_key,
            task_type=task_type,
            profile_text=profile_text,
        )
        return {
            "memory_key": memory_key,
            "profile_text": profile_text,
            "updated": True,
        }
