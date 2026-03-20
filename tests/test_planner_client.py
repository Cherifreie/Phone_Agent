"""Tests for planner client helpers."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from phone_agent.cli.android import parse_args
from phone_agent.compiler.planner_client import (
    DEEPSEEK_PLAN_BASE_URL,
    DEEPSEEK_PLAN_MODEL,
    PlannerClient,
    build_deepseek_plan_model_config,
    build_planner_model_config,
    parse_plan_text,
    resolve_planner_runtime_config,
)


class PlannerClientConfigTests(unittest.TestCase):
    def test_deepseek_plan_config_uses_official_defaults(self) -> None:
        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        old_base_url = os.environ.pop("DEEPSEEK_BASE_URL", None)
        old_model = os.environ.pop("DEEPSEEK_MODEL", None)
        try:
            config = build_deepseek_plan_model_config()
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key
            if old_base_url is not None:
                os.environ["DEEPSEEK_BASE_URL"] = old_base_url
            if old_model is not None:
                os.environ["DEEPSEEK_MODEL"] = old_model

        self.assertEqual(config.base_url, DEEPSEEK_PLAN_BASE_URL)
        self.assertEqual(config.model_name, DEEPSEEK_PLAN_MODEL)

    def test_planner_config_falls_back_to_main_model(self) -> None:
        args = parse_args(
            [
                "--base-url",
                "https://main.example/v1",
                "--model",
                "main-model",
                "--apikey",
                "main-key",
            ]
        )

        runtime = resolve_planner_runtime_config(args)
        planner_model = build_planner_model_config(args)

        self.assertEqual(runtime.base_url, "https://main.example/v1")
        self.assertEqual(runtime.model_name, "main-model")
        self.assertEqual(runtime.api_key, "main-key")
        self.assertEqual(planner_model.base_url, "https://main.example/v1")
        self.assertEqual(planner_model.model_name, "main-model")
        self.assertEqual(planner_model.api_key, "main-key")

    def test_parse_plan_text_extracts_numbered_steps(self) -> None:
        content = "<plan>\n1. 打开微信\n2. 给张三发消息\n3. 保持暂不发送\n</plan>"

        self.assertEqual(
            parse_plan_text(content),
            ["打开微信", "给张三发消息", "保持暂不发送"],
        )

    def test_plan_stream_collects_raw_text_and_timing(self) -> None:
        config = build_deepseek_plan_model_config()
        client = PlannerClient(config)

        chunks = iter(
            [
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="<plan>\n1. 打开微信"))]
                ),
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="\n2. 给张三发消息\n</plan>"))]
                ),
            ]
        )
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: chunks))
        )

        with patch(
            "phone_agent.compiler.planner_client.time.perf_counter",
            side_effect=[10.0, 10.2, 10.8],
        ):
            result = client.plan(
                raw_query="打开微信给张三发消息",
                preference_texts=[],
                fallback_plan=[],
            )

        self.assertEqual(result.plan_text, "<plan>\n1. 打开微信\n2. 给张三发消息\n</plan>")
        self.assertEqual(result.raw_content, "<plan>\n1. 打开微信\n2. 给张三发消息\n</plan>")
        self.assertEqual(result.source, "model")
        self.assertAlmostEqual(result.time_to_first_token or 0.0, 0.2, places=6)
        self.assertAlmostEqual(result.total_time or 0.0, 0.8, places=6)


if __name__ == "__main__":
    unittest.main()
