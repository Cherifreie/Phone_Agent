"""Tests for the first-turn task compiler pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from phone_agent.compiler import compile_task
from phone_agent.memory import MemoryRepository
from phone_agent.middleware import FirstTurnBootstrapManager, build_first_turn_context


class CompilerPipelineTests(unittest.TestCase):
    def test_compile_task_matches_food_domain(self) -> None:
        compiled = compile_task(raw_query="打开美团，搜索附近评分高的黄焖鸡，先别下单")

        self.assertEqual(compiled["task_type"], "food")
        self.assertIn("food.profile", compiled["retrieval_hints"])
        self.assertIn("agent.profile", compiled["retrieval_hints"])
        self.assertIn("未明确预算范围", compiled["missing_info"])
        self.assertEqual(
            compiled["plan_steps"],
            [
                "打开美团",
                "搜索附近评分高的黄焖鸡，并保持不执行下单",
            ],
        )

    def test_compile_task_handles_empty_input(self) -> None:
        compiled = compile_task(raw_query="   ")

        self.assertEqual(compiled["task_type"], "agent")
        self.assertEqual(compiled["missing_info"], ["用户原始需求为空"])
        self.assertEqual(compiled["retrieval_hints"], ["agent.profile"])
        self.assertEqual(compiled["plan_steps"], ["先明确要处理的目标。"])

    def test_compile_task_splits_cross_app_long_chain(self) -> None:
        compiled = compile_task(
            raw_query="打开微信给张三发消息，然后去美团点一份黄焖鸡，最后回到微信把订单截图发给他"
        )

        self.assertEqual(compiled["task_type"], "messaging")
        self.assertEqual(
            compiled["plan_steps"],
            [
                "打开微信给张三发消息",
                "去美团点一份黄焖鸡",
                "回到微信把订单截图发给他",
            ],
        )

    def test_context_builder_handles_empty_profiles(self) -> None:
        context = build_first_turn_context(
            raw_query="给张三发个消息",
            plan_steps=["定位张三相关沟通入口", "准备消息内容，并保持不直接发送"],
            profile_items=[],
            max_profile_chars=120,
        )

        self.assertIn("<plan>", context)
        self.assertIn("1. 定位张三相关沟通入口", context)
        self.assertIn("<prefer>", context)
        self.assertIn("<request>", context)
        self.assertNotIn("<taskspec>", context)

    def test_context_builder_preserves_model_plan_text(self) -> None:
        raw_plan = "<plan>\n1. 打开微信\n接着去美团下单\n现在开始执行第一步\n</plan>"

        context = build_first_turn_context(
            raw_query="打开微信然后去美团",
            plan_steps=["rule-plan-should-not-appear"],
            profile_items=[],
            max_profile_chars=120,
            plan_text=raw_plan,
        )

        self.assertIn(raw_plan, context)
        self.assertNotIn("rule-plan-should-not-appear", context)

    def test_bootstrap_manager_filters_rule_like_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = MemoryRepository(Path(temp_dir) / "memory.sqlite3")
            repo.upsert_memory(
                memory_key="food.profile",
                task_type="food",
                profile_text="用户点外卖时偏少辣。",
            )
            repo.upsert_memory(
                memory_key="agent.profile",
                task_type="agent",
                profile_text="涉及支付、发送、删除、提交等高风险动作前先确认。",
            )

            prepared = FirstTurnBootstrapManager(repo, max_profile_chars=120).prepare(
                raw_query="帮我点个外卖",
            )

        self.assertEqual(prepared.compiled_task["task_type"], "food")
        self.assertEqual(
            [item["memory_key"] for item in prepared.profiles],
            ["food.profile"],
        )
        self.assertIn("<prefer>", prepared.first_turn_context)
        self.assertIn("<plan>", prepared.first_turn_context)
        self.assertIn("用户点外卖时偏少辣", prepared.first_turn_context)
        self.assertNotIn("高风险动作前先确认", prepared.first_turn_context)


if __name__ == "__main__":
    unittest.main()
