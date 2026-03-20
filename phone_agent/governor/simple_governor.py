"""Low-entropy execution-state governor for ReAct follow-up turns."""

from __future__ import annotations

from phone_agent.compiler.taskspec_compiler import TASK_TYPE_TO_ZH
from phone_agent.governor.base import ExecutionGovernor, ExecutionSnapshot


class SimpleExecutionGovernor(ExecutionGovernor):
    """Build compact progress context between thinking and execution layers."""

    def __init__(self, max_recent_actions: int = 4):
        self.max_recent_actions = max_recent_actions

    def build_context(self, snapshot: ExecutionSnapshot) -> str:
        task_type_zh = TASK_TYPE_TO_ZH.get(snapshot.task_type, snapshot.task_type)
        recent_actions = self._compress_actions(snapshot.recent_actions)
        pending_items = self._build_pending_items(snapshot)
        risk_items = self._build_risk_items(snapshot)

        lines = [
            "【执行态治理】",
            f"任务类型：{task_type_zh}",
            f"当前阶段：第 {snapshot.step_count} 步，当前应用：{snapshot.current_app}",
            "",
            "任务主目标：",
            snapshot.task_summary,
            "",
            "已完成阶段：",
            recent_actions,
            "",
            "待完成阶段：",
            pending_items,
            "",
            "执行约束：",
            risk_items,
            "",
            "用户原始需求：",
            snapshot.raw_query,
        ]

        return "\n".join(lines)

    def _compress_actions(self, actions: list[str]) -> str:
        if not actions:
            return "尚未形成有效执行动作。"

        compressed: list[str] = []
        for action in actions[-self.max_recent_actions :]:
            if not compressed or compressed[-1] != action:
                compressed.append(action)

        return " -> ".join(compressed)

    def _build_pending_items(self, snapshot: ExecutionSnapshot) -> str:
        items: list[str] = []

        if snapshot.missing_info:
            items.append(f"优先补齐：{'、'.join(snapshot.missing_info)}")

        items.append("基于当前页面继续推进未完成的子任务，不要回退到已经确认完成的低价值步骤")

        if snapshot.task_type in {"food", "shopping", "payment", "messaging"}:
            items.append("涉及高风险动作时，先停在确认前一步")

        return "；".join(items) + "。"

    def _build_risk_items(self, snapshot: ExecutionSnapshot) -> str:
        items = [
            "压缩历史步骤，只保留当前推进所需的关键信息",
            "如果页面反馈与预期不一致，先根据当前界面重新规划",
        ]

        if snapshot.task_type in {"payment", "shopping", "food", "messaging"}:
            items.append("支付、发送、删除、提交前优先确认")

        return "；".join(items) + "。"
