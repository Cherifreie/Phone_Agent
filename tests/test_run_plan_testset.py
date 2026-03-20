"""Tests for the planner testset batch runner."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_plan_testset


class PlanTestsetRunnerTests(unittest.TestCase):
    def test_collect_cases_flattens_short_and_long_cases(self) -> None:
        testset = {
            "categories": [
                {
                    "category_id": "food_delivery",
                    "name_zh": "美食外卖",
                    "short_chain_tasks": [
                        {
                            "case_id": "food_01",
                            "task": "打开美团搜索黄焖鸡",
                            "chain_type": "short",
                            "expected_complexity": "medium",
                            "planning_focus": ["餐品搜索"],
                        }
                    ],
                }
            ],
            "long_chain_tasks": [
                {
                    "case_id": "long_01",
                    "title": "晚餐 + 通知",
                    "task": "先点外卖再发微信",
                    "chain_type": "long",
                    "expected_complexity": "high",
                    "planning_focus": ["跨 App 切换"],
                }
            ],
        }

        cases = run_plan_testset.collect_cases(testset)

        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0]["scene"], "美食外卖")
        self.assertEqual(cases[1]["category_id"], "long_chain_tasks")
        self.assertEqual(cases[1]["title"], "晚餐 + 通知")

    def test_run_cases_records_ok_empty_and_error(self) -> None:
        cases = [
            {
                "case_id": "ok_case",
                "chain_type": "short",
                "category_id": "social",
                "scene": "社交通讯",
                "title": "",
                "task": "ok",
                "expected_complexity": "low",
                "planning_focus": [],
            },
            {
                "case_id": "empty_case",
                "chain_type": "short",
                "category_id": "social",
                "scene": "社交通讯",
                "title": "",
                "task": "empty",
                "expected_complexity": "low",
                "planning_focus": [],
            },
            {
                "case_id": "error_case",
                "chain_type": "long",
                "category_id": "long_chain_tasks",
                "scene": "长链任务",
                "title": "错误样例",
                "task": "error",
                "expected_complexity": "high",
                "planning_focus": [],
            },
        ]

        class FakePlanner:
            def plan(
                self,
                *,
                raw_query: str,
                preference_texts: list[str],
                fallback_plan: list[str],
            ):
                if raw_query == "error":
                    raise RuntimeError("planner boom")
                if raw_query == "empty":
                    return SimpleNamespace(plan_text=None, raw_content="", source="model")
                return SimpleNamespace(
                    plan_text="<plan>1. ok</plan>",
                    raw_content="<plan>1. ok</plan>",
                    source="model",
                )

        results = run_plan_testset.run_cases(cases, FakePlanner())

        self.assertEqual([item["status"] for item in results], ["ok", "empty", "error"])
        self.assertEqual(results[2]["error_message"], "planner boom")

    def test_main_writes_json_and_markdown_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / "taskspec_testset.json"
            output_prefix = temp_path / "plan_testset_outputs"
            input_path.write_text(
                json.dumps(
                    {
                        "categories": [
                            {
                                "category_id": "food_delivery",
                                "name_zh": "美食外卖",
                                "short_chain_tasks": [
                                    {
                                        "case_id": "food_01",
                                        "task": "打开美团搜索黄焖鸡",
                                        "chain_type": "short",
                                        "expected_complexity": "medium",
                                        "planning_focus": ["餐品搜索"],
                                    }
                                ],
                            }
                        ],
                        "long_chain_tasks": [],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                patch.object(run_plan_testset, "load_local_env"),
                patch.object(run_plan_testset, "build_deepseek_plan_model_config") as build_config,
                patch.object(run_plan_testset, "PlannerClient") as planner_client_class,
            ):
                build_config.return_value = SimpleNamespace(
                    base_url="https://api.deepseek.com",
                    model_name="deepseek-chat",
                    api_key="test-key",
                    lang="cn",
                )
                planner_client = planner_client_class.return_value
                planner_client.plan.return_value = SimpleNamespace(
                    plan_text="<plan>1. 打开美团</plan>",
                    raw_content="<plan>1. 打开美团</plan>",
                    source="model",
                )
                exit_code = run_plan_testset.main(
                    [
                        "--input",
                        str(input_path),
                        "--output-prefix",
                        str(output_prefix),
                    ]
                )

            self.assertEqual(exit_code, 0)
            json_output = output_prefix.with_suffix(".json")
            md_output = output_prefix.with_suffix(".md")
            self.assertTrue(json_output.exists())
            self.assertTrue(md_output.exists())

            payload = json.loads(json_output.read_text(encoding="utf-8"))
            self.assertEqual(payload["model"], "deepseek-chat")
            self.assertEqual(payload["base_url"], "https://api.deepseek.com")
            self.assertEqual(payload["case_count"], 1)
            self.assertEqual(payload["results"][0]["planner_raw_output"], "<plan>1. 打开美团</plan>")
            markdown = md_output.read_text(encoding="utf-8")
            self.assertIn("Case food_01", markdown)
            self.assertIn("<plan>1. 打开美团</plan>", markdown)


if __name__ == "__main__":
    unittest.main()
