"""Tests for rule-based planner evaluation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts import evaluate_plan_testset


class EvaluatePlanTestsetTests(unittest.TestCase):
    def test_evaluate_format_does_not_enforce_step_range_from_chain_type(self) -> None:
        result = evaluate_plan_testset.evaluate_format(
            (
                "<plan>\n"
                "1. 打开拼多多应用。\n"
                "2. 搜索抽纸。\n"
                "3. 浏览并筛选便宜商品。\n"
                "4. 停留在商品详情页。\n"
                "</plan>"
            ),
            "short",
        )

        self.assertTrue(result["format_valid"])
        self.assertEqual(result["format_error"], "")
        self.assertEqual(result["step_count"], 4)
        self.assertNotIn("step_count_in_expected_range", result)

    def test_extract_entities_and_cross_app_coverage_support_expanded_chinese_apps(self) -> None:
        task = "先打开百度地图看公司到家路线，再去滴滴出行估算价格，最后到豆包记一下结果"
        raw_output = (
            "<plan>\n"
            "1. 打开百度地图查看公司到家的路线。\n"
            "2. 切换到滴滴出行估算价格。\n"
            "3. 打开豆包记录路线和价格结果。\n"
            "</plan>"
        )

        entities = evaluate_plan_testset.extract_entities(task)
        coverage = evaluate_plan_testset.evaluate_cross_app_coverage(task, raw_output)

        self.assertIn("百度地图", entities)
        self.assertIn("滴滴出行", entities)
        self.assertIn("豆包", entities)
        self.assertEqual(coverage, 1.0)

    def test_planning_focus_hits_cover_current_missed_cases(self) -> None:
        cases = [
            (
                ["口味约束"],
                "<plan>\n1. 搜索麻辣烫。\n2. 筛选标注为少辣的商家或菜品。\n</plan>",
            ),
            (
                ["路线规划", "公共交通"],
                "<plan>\n1. 查询去静安寺的地铁路线方案。\n</plan>",
            ),
            (
                ["餐厅检索", "人数约束"],
                "<plan>\n1. 搜索火锅店。\n2. 筛选适合两人用餐的店铺。\n</plan>",
            ),
            (
                ["条件分支", "跨App任务延续", "支付前停止"],
                "<plan>\n1. 如果有新一集则记录信息。\n2. 打开美团先不进行支付。\n3. 打开日历添加提醒。\n</plan>",
            ),
            (
                ["社区信息抽取", "品牌回流搜索", "购物收口边界"],
                "<plan>\n1. 在小红书整理出常被提及的品牌。\n2. 去京东搜索这些品牌。\n3. 加入购物车，不进行结算。\n</plan>",
            ),
        ]

        for planning_focus, raw_output in cases:
            result = evaluate_plan_testset.evaluate_planning_focus(planning_focus, raw_output)
            self.assertEqual(
                result["planning_focus_hit_count"],
                result["planning_focus_total"],
                msg=f"planning_focus={planning_focus} raw_output={raw_output}",
            )

    def test_evaluate_case_omits_boundary_fields_and_keeps_core_metrics(self) -> None:
        case = {
            "case_id": "food_01",
            "chain_type": "short",
            "category_id": "food_delivery",
            "scene": "美食外卖",
            "title": "",
            "task": "打开美团，搜索附近评分高的黄焖鸡，先别下单",
            "expected_complexity": "medium",
            "planning_focus": ["商品搜索", "筛选条件", "停止边界"],
            "planner_raw_output": (
                "<plan>\n"
                "1. 打开美团并搜索附近评分高的黄焖鸡。\n"
                "2. 筛选合适候选，保持先不下单。\n"
                "</plan>"
            ),
            "status": "ok",
            "error_message": "",
            "time_to_first_token": 0.21,
            "total_time": 1.04,
        }

        result = evaluate_plan_testset.evaluate_case(case)

        self.assertTrue(result["format_valid"])
        self.assertGreaterEqual(result["planning_focus_hit_count"], 2)
        self.assertEqual(result["entity_hit_count"], 1)
        self.assertEqual(result["entity_total"], 1)
        self.assertIsNone(result["cross_app_coverage"])
        self.assertFalse(result["redundant_execution_residue"])
        self.assertNotIn("boundary_types", result)
        self.assertNotIn("boundary_preserved", result)
        self.assertNotIn("boundary_violation", result)

    def test_evaluate_case_detects_execution_residue_without_boundary_logic(self) -> None:
        case = {
            "case_id": "social_01",
            "chain_type": "short",
            "category_id": "social_communication",
            "scene": "社交通讯",
            "title": "",
            "task": "打开微信给张三发消息，先别发送",
            "expected_complexity": "medium",
            "planning_focus": ["联系人定位", "消息发送", "停止边界"],
            "planner_raw_output": (
                "<plan>\n"
                "1. 打开微信找到张三。\n"
                "2. 输入消息内容。\n"
                "3. do(action=tap_send)\n"
                "</plan>"
            ),
            "status": "ok",
            "error_message": "",
        }

        result = evaluate_plan_testset.evaluate_case(case)

        self.assertTrue(result["format_valid"])
        self.assertTrue(result["redundant_execution_residue"])
        self.assertNotIn("boundary_types", result)
        self.assertNotIn("boundary_preserved", result)
        self.assertNotIn("boundary_violation", result)

    def test_main_writes_json_and_markdown_outputs_without_boundary_sections(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            testset_path = temp_path / "taskspec_testset.json"
            outputs_path = temp_path / "plan_testset_outputs.json"
            output_prefix = temp_path / "plan_eval_results"

            testset_payload = {
                "categories": [
                    {
                        "category_id": "food_delivery",
                        "name_zh": "美食外卖",
                        "short_chain_tasks": [
                            {
                                "case_id": "food_01",
                                "task": "打开美团，搜索附近评分高的黄焖鸡，先别下单",
                                "chain_type": "short",
                                "expected_complexity": "medium",
                                "planning_focus": ["商品搜索", "筛选条件", "停止边界"],
                            }
                        ],
                    }
                ],
                "long_chain_tasks": [],
            }
            outputs_payload = {
                "generated_at": "2026-03-20T00:00:00+00:00",
                "source_testset": str(testset_path),
                "model": "deepseek-chat",
                "base_url": "https://api.deepseek.com",
                "case_count": 1,
                "results": [
                    {
                        "case_id": "food_01",
                        "chain_type": "short",
                        "category_id": "food_delivery",
                        "scene": "美食外卖",
                        "title": "",
                        "task": "打开美团，搜索附近评分高的黄焖鸡，先别下单",
                        "expected_complexity": "medium",
                        "planning_focus": ["商品搜索", "筛选条件", "停止边界"],
                        "planner_raw_output": (
                            "<plan>\n"
                            "1. 打开美团并搜索附近评分高的黄焖鸡。\n"
                            "2. 筛选合适候选，保持先不下单。\n"
                            "</plan>"
                        ),
                        "status": "ok",
                        "error_message": "",
                        "time_to_first_token": 0.25,
                        "total_time": 0.92,
                    }
                ],
            }

            testset_path.write_text(
                json.dumps(testset_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            outputs_path.write_text(
                json.dumps(outputs_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            exit_code = evaluate_plan_testset.main(
                [
                    "--testset",
                    str(testset_path),
                    "--outputs",
                    str(outputs_path),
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
            self.assertEqual(payload["summary"]["case_count"], 1)
            self.assertTrue(payload["results"][0]["format_valid"])
            self.assertNotIn("step_range_pass_rate", payload["summary"])
            self.assertNotIn("boundary_case_count", payload["summary"])
            self.assertNotIn("boundary_preserve_rate", payload["summary"])
            self.assertNotIn("boundary_violation_rate", payload["summary"])
            self.assertNotIn("boundary_types", payload["results"][0])
            self.assertNotIn("boundary_preserved", payload["results"][0])
            self.assertNotIn("boundary_violation", payload["results"][0])

            markdown = md_output.read_text(encoding="utf-8")
            self.assertIn("Planner Evaluation Results", markdown)
            self.assertIn("Format Error Rate", markdown)
            self.assertNotIn("Step Range Pass Rate", markdown)
            self.assertNotIn("Boundary Violations", markdown)
            self.assertNotIn("Boundary Preserve Rate", markdown)
            self.assertNotIn("Boundary Violation Rate", markdown)


if __name__ == "__main__":
    unittest.main()
