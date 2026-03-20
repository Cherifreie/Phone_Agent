"""Planner model configuration helpers and text-only first-turn planner."""

from __future__ import annotations

import os
import time
from argparse import Namespace
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from phone_agent.model import ModelConfig

DEEPSEEK_PLAN_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_PLAN_MODEL = "deepseek-chat"

PLANNER_SYSTEM_PROMPT = """你是手机任务首轮编译器。
请把用户原始需求整理成一份简洁清晰的待办计划，用于后续执行模型理解任务主线。
你必须严格按照要求输出以下格式：
<plan>{plan}</plan>

其中：
- {plan} 是你基于用户的原始需求生成的步骤，使用 `1. 2. 3.` 的编号形式。
- 每个步骤必须换行，一行只允许一个步骤，不要把多个步骤写在同一行。
- 输出内容应当完整包裹在 `<plan>...</plan>` 中。
- 输出应当直接给出结果，不附加额外说明。

生成计划时请遵循以下原则：
- 计划应当体现任务主线，让后续模型一眼看出“先做什么，再做什么，最后停在哪里”。
- 简单任务整理为 2 到 3 步；跨 App 或长链任务整理为 3 到 6 步。
- 每一步描述一个阶段性的子目标，语言简洁、明确、可推进。
- 步骤应当面向任务推进，而不是界面细节。
- 如果用户给出了限制、条件或停顿边界，例如“先别发”“先别下单”“先别支付”“先不要提交”，应当自然融合到对应步骤中，使计划在正确的位置停住。
- 如果用户表达中包含筛选条件、偏好方向、目标对象、顺序关系或结果要求，应当合并进相关步骤，使计划更完整。
- 计划应当优先保留用户真正关心的目标、顺序、条件和边界，使任务结构更清晰。
- 当任务是复合任务时，应先拆出主阶段，再按先后顺序整理为连续步骤。
- 当任务信息不完全时，先基于已有信息整理出一份可理解的高层计划，保持任务主线清楚。
"""


@dataclass(slots=True)
class PlannerRuntimeConfig:
    """Resolved runtime configuration for the first-turn planner model."""

    base_url: str
    model_name: str
    api_key: str

    def to_model_config(self, *, lang: str = "cn") -> ModelConfig:
        """Convert planner runtime settings into the shared model config type."""

        return ModelConfig(
            base_url=self.base_url,
            model_name=self.model_name,
            api_key=self.api_key,
            lang=lang,
        )


@dataclass(slots=True)
class PlannerResult:
    """Result returned by the first-turn planner."""

    plan_text: str | None
    raw_content: str
    source: str
    time_to_first_token: float | None = None
    total_time: float | None = None


def build_deepseek_plan_model_config(*, lang: str = "cn") -> ModelConfig:
    """Build the dedicated DeepSeek config used by planner-only flows."""

    return ModelConfig(
        base_url=os.getenv("DEEPSEEK_BASE_URL", DEEPSEEK_PLAN_BASE_URL),
        model_name=os.getenv("DEEPSEEK_MODEL", DEEPSEEK_PLAN_MODEL),
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        lang=lang,
    )


def resolve_planner_runtime_config(args: Namespace) -> PlannerRuntimeConfig:
    """Resolve planner model config, falling back to the main model when absent."""

    return PlannerRuntimeConfig(
        base_url=getattr(args, "planner_base_url", None) or args.base_url,
        model_name=getattr(args, "planner_model", None) or args.model,
        api_key=getattr(args, "planner_apikey", None) or args.apikey,
    )


def build_planner_model_config(args: Namespace) -> ModelConfig:
    """Build a ModelConfig for the planner model with main-model fallback."""

    runtime_config = resolve_planner_runtime_config(args)
    return runtime_config.to_model_config(lang=getattr(args, "lang", "cn"))


def parse_plan_text(content: str) -> list[str]:
    """Parse planner output into clean step strings."""

    text = content.strip()
    if "<plan>" in text and "</plan>" in text:
        text = text.split("<plan>", 1)[1].split("</plan>", 1)[0]

    steps: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("<plan>"):
            line = line[len("<plan>") :].strip()
        if line in {"<plan>", "</plan>"}:
            continue
        if line[0].isdigit() and ". " in line:
            line = line.split(". ", 1)[1].strip()
        elif line.startswith(("- ", "* ", "• ")):
            line = line[2:].strip()
        if line:
            steps.append(line)
    return steps


class PlannerClient:
    """Call a text-only model to generate first-turn plan steps."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    def plan(
        self,
        *,
        raw_query: str,
        preference_texts: list[str],
        fallback_plan: list[str],
    ) -> PlannerResult:
        start_time = time.perf_counter()
        time_to_first_token: float | None = None
        stream = self.client.chat.completions.create(
            model=self.config.model_name,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_message(raw_query, preference_texts)},
            ],
            max_tokens=1000,
            temperature=0.0,
            stream=True,
        )
        raw_parts: list[str] = []
        for chunk in stream:
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content
            if content is None:
                continue
            if time_to_first_token is None:
                time_to_first_token = time.perf_counter() - start_time
            raw_parts.append(content)

        raw_content = "".join(raw_parts)
        total_time = time.perf_counter() - start_time
        if not raw_content.strip():
            return PlannerResult(
                plan_text=None,
                raw_content=raw_content,
                source="model_fallback_to_rule",
                time_to_first_token=time_to_first_token,
                total_time=total_time,
            )
        return PlannerResult(
            plan_text=raw_content.strip(),
            raw_content=raw_content,
            source="model",
            time_to_first_token=time_to_first_token,
            total_time=total_time,
        )

    def _build_user_message(self, raw_query: str, preference_texts: list[str]) -> str:
        lines = ["<request>", raw_query, "</request>"]
        if preference_texts:
            lines.extend(["<prefer>", *preference_texts, "</prefer>"])
        return "\n".join(lines)
