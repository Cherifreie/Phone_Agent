"""Tests for SQLite-backed memory and task log storage."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from phone_agent.memory import MemoryRepository, TaskLogRecord


class MemoryRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo = MemoryRepository(Path(self.temp_dir.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_retrieve_memory_preserves_retrieval_hint_order(self) -> None:
        self.repo.upsert_memory("agent.profile", "agent", "先确认高风险动作。")
        self.repo.upsert_memory("food.profile", "food", "偏好少辣，预算 30 到 50 元。")

        profiles = self.repo.retrieve_memory(
            retrieval_hints=["food.profile", "agent.profile"],
        )

        self.assertEqual(
            [item["memory_key"] for item in profiles],
            ["food.profile", "agent.profile"],
        )

    def test_write_task_log_and_rebuild_profile(self) -> None:
        self.repo.write_task_log(
            TaskLogRecord(
                task_id="t1",
                task_type="food",
                app="meituan",
                raw_query="帮我点黄焖鸡",
                task_summary="用户当前希望完成一次外卖相关操作。",
                trajectory_summary="共执行 2 步，关键动作：Launch(美团)、Tap(搜索框)",
                result_summary="用户最近偏好少辣，价格在 30 到 50 元之间；下单前先确认。",
                created_at="2026-03-19T00:00:00+00:00",
            )
        )
        self.repo.write_task_log(
            TaskLogRecord(
                task_id="t2",
                task_type="food",
                app="meituan",
                raw_query="帮我点个外卖",
                task_summary="用户当前希望完成一次外卖相关操作。",
                trajectory_summary="共执行 3 步，关键动作：Launch(美团)、Type(黄焖鸡)、Interact",
                result_summary="用户最近偏好少辣，价格在 30 到 50 元之间；涉及下单时先确认。",
                created_at="2026-03-19T00:10:00+00:00",
            )
        )

        rebuilt = self.repo.rebuild_profile_from_logs(task_type="food", limit=5)
        profiles = self.repo.retrieve_memory(["food.profile"])

        self.assertEqual(rebuilt["memory_key"], "food.profile")
        self.assertTrue(rebuilt["profile_text"])
        self.assertTrue(rebuilt["updated"])
        self.assertEqual(len(profiles), 1)
        self.assertIn("少辣", profiles[0]["profile_text"])
        self.assertNotIn("确认", profiles[0]["profile_text"])

    def test_rebuild_profile_requires_multiple_logs(self) -> None:
        self.repo.write_task_log(
            TaskLogRecord(
                task_id="t1",
                task_type="food",
                app="meituan",
                raw_query="帮我点个外卖",
                task_summary="用户当前希望完成一次外卖相关操作。",
                trajectory_summary="共执行 1 步，关键动作：Launch(美团)",
                result_summary="用户偏好少辣，下单前先确认。",
                created_at="2026-03-19T00:00:00+00:00",
            )
        )

        rebuilt = self.repo.rebuild_profile_from_logs(task_type="food", limit=5)

        self.assertEqual(rebuilt["memory_key"], "food.profile")
        self.assertEqual(rebuilt["profile_text"], "")
        self.assertFalse(rebuilt["updated"])
        self.assertEqual(rebuilt["reason"], "insufficient_logs")

    def test_init_schema_migrates_legacy_user_scoped_tables(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "memory.sqlite3"
            connection = sqlite3.connect(db_path)
            connection.executescript(
                """
                CREATE TABLE user_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    app TEXT,
                    profile_text TEXT NOT NULL
                );

                CREATE UNIQUE INDEX uniq_user_memory
                ON user_memory(user_id, memory_key);

                INSERT INTO user_memory(user_id, memory_key, task_type, app, profile_text)
                VALUES
                    ('u1', 'food.profile', 'food', NULL, '旧画像 A'),
                    ('u2', 'food.profile', 'food', NULL, '旧画像 B'),
                    ('u1', 'agent.profile', 'agent', NULL, '旧画像 C');

                CREATE TABLE task_log (
                    task_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    app TEXT,
                    raw_query TEXT NOT NULL,
                    task_summary TEXT NOT NULL,
                    trajectory_summary TEXT NOT NULL,
                    result_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX idx_task_log_user_task_type_created_at
                ON task_log(user_id, task_type, created_at DESC);

                INSERT INTO task_log(
                    task_id, user_id, task_type, app, raw_query, task_summary,
                    trajectory_summary, result_summary, created_at
                )
                VALUES (
                    't1', 'u1', 'food', 'meituan', '帮我点个外卖', '旧摘要',
                    '旧轨迹', '旧结果', '2026-03-19T00:00:00+00:00'
                );
                """
            )
            connection.commit()
            connection.close()

            repo = MemoryRepository(db_path)

            profiles = repo.retrieve_memory(["food.profile", "agent.profile"])
            logs = repo.list_task_logs("food")

        self.assertEqual(
            [item["memory_key"] for item in profiles],
            ["food.profile", "agent.profile"],
        )
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["task_id"], "t1")
        self.assertEqual(profiles[0]["profile_text"], "旧画像 B")


if __name__ == "__main__":
    unittest.main()
