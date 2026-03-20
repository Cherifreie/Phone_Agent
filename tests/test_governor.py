"""Tests for execution-state governance during long-chain runs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from phone_agent.agent import AgentConfig, PhoneAgent
from phone_agent.config.feature_flags import FeatureFlags
from phone_agent.governor import ExecutionSnapshot, SimpleExecutionGovernor
from phone_agent.model import ModelConfig


class GovernorTests(unittest.TestCase):
    def test_simple_execution_governor_builds_compact_context(self) -> None:
        governor = SimpleExecutionGovernor(max_recent_actions=3)
        snapshot = ExecutionSnapshot(
            step_count=4,
            current_app="美团",
            task_type="food",
            task_summary="用户当前希望完成一次外卖相关操作。",
            raw_query="帮我点个外卖",
            missing_info=["未明确预算范围"],
            recent_actions=["Launch(美团)", "Tap(搜索框)", "Type(黄焖鸡)", "Tap(筛选)"],
        )

        context = governor.build_context(snapshot)

        self.assertIn("【执行态治理】", context)
        self.assertIn("当前阶段：第 4 步，当前应用：美团", context)
        self.assertIn("待完成阶段：", context)
        self.assertIn("未明确预算范围", context)
        self.assertIn("Tap(搜索框)", context)
        self.assertNotIn("Launch(美团)", context)

    def test_agent_followup_prompt_uses_execution_governor(self) -> None:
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
                        enable_execution_governor=True,
                    ),
                ),
            )

            agent._current_task = "帮我点个外卖"
            agent._prepare_first_turn_prompt(agent._current_task)
            agent._step_count = 2
            agent._record_action({"action": "Launch", "app": "美团"}, None)
            agent._record_action({"action": "Tap", "message": "搜索框"}, None)

            prompt = agent._build_followup_execution_context("美团")

            self.assertIn("【执行态治理】", prompt)
            self.assertIn("当前应用：美团", prompt)
            self.assertIn("任务主目标：", prompt)
            self.assertIn("已完成阶段：", prompt)


if __name__ == "__main__":
    unittest.main()
