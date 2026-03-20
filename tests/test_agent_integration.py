"""Tests for lightweight agent integration with first-turn enhancement."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from phone_agent.agent import AgentConfig, PhoneAgent
from phone_agent.config.feature_flags import FeatureFlags
from phone_agent.model import ModelConfig


class AgentIntegrationTests(unittest.TestCase):
    def test_prepare_first_turn_prompt_reads_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "memory.sqlite3"
            agent = PhoneAgent(
                model_config=ModelConfig(base_url="http://localhost:8000/v1"),
                agent_config=AgentConfig(
                    verbose=False,
                    memory_db_path=str(db_path),
                    feature_flags=FeatureFlags(
                        enable_first_turn_enhancement=True,
                        enable_task_logging=True,
                    ),
                ),
            )
            agent._memory_repository.upsert_memory(  # type: ignore[union-attr]
                memory_key="food.profile",
                task_type="food",
                profile_text="用户点外卖时偏少辣。",
            )

            prompt = agent._prepare_first_turn_prompt("帮我点个外卖")

            self.assertIn("<plan>", prompt)
            self.assertIn("<prefer>", prompt)
            self.assertIn("用户点外卖时偏少辣", prompt)

    def test_finalize_task_persists_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "memory.sqlite3"
            agent = PhoneAgent(
                model_config=ModelConfig(base_url="http://localhost:8000/v1"),
                agent_config=AgentConfig(
                    verbose=False,
                    memory_db_path=str(db_path),
                    feature_flags=FeatureFlags(
                        enable_first_turn_enhancement=True,
                        enable_task_logging=True,
                    ),
                ),
            )

            agent._current_task = "帮我点个外卖"
            agent._prepare_first_turn_prompt(agent._current_task)
            agent._record_action({"_metadata": "do", "action": "Launch", "app": "美团"}, None)
            agent._finalize_task("任务完成")

            logs = agent._memory_repository.list_task_logs("food")  # type: ignore[union-attr]
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["result_summary"], "任务完成")


if __name__ == "__main__":
    unittest.main()
