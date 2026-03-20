"""Rule-based first-turn task compiler."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from enum import StrEnum

from phone_agent.compiler.preference_retriever import dedupe_hints, retrieval_hints_for_task_type
from phone_agent.compiler.task_normalizer import normalize_query


class TaskType(StrEnum):
    FOOD = "food"
    TRAVEL = "travel"
    CALENDAR = "calendar"
    MESSAGING = "messaging"
    SHOPPING = "shopping"
    PAYMENT = "payment"
    FILE = "file"
    SYSTEM = "system"
    AGENT = "agent"


TASK_TYPE_TO_ZH: dict[str, str] = {
    TaskType.FOOD: "外卖",
    TaskType.TRAVEL: "出行",
    TaskType.CALENDAR: "日程",
    TaskType.MESSAGING: "消息",
    TaskType.SHOPPING: "购物",
    TaskType.PAYMENT: "支付",
    TaskType.FILE: "文件",
    TaskType.SYSTEM: "系统",
    TaskType.AGENT: "通用代理",
}

_TASK_RULES: list[tuple[TaskType, tuple[str, ...]]] = [
    (TaskType.FOOD, ("外卖", "点餐", "美团", "饿了么", "奶茶", "咖啡", "早餐", "吃的")),
    (TaskType.TRAVEL, ("高铁", "火车", "机票", "打车", "叫车", "出行", "地铁", "航班", "酒店", "行程", "机场")),
    (TaskType.CALENDAR, ("日程", "会议", "提醒", "日历", "待办", "安排", "预约")),
    (TaskType.MESSAGING, ("消息", "发给", "回复", "群", "微信", "聊天", "短信", "发消息", "发个消息")),
    (TaskType.SHOPPING, ("下单", "购物", "商品", "购物车", "淘宝", "京东", "拼多多", "买", "鞋", "外套", "耳机", "鼠标", "充电宝", "扩展坞", "防晒霜", "空气炸锅")),
    (TaskType.PAYMENT, ("转账", "支付", "付款", "收款", "打款", "红包", "扫码", "账单", "还款")),
    (TaskType.FILE, ("文件", "文档", "简历", "图片", "分享文件", "pdf", "word", "表格")),
    (TaskType.SYSTEM, ("设置", "蓝牙", "wifi", "亮度", "勿扰", "系统", "权限", "定位")),
]

_TASK_ANCHORS: dict[TaskType, tuple[str, ...]] = {
    TaskType.FOOD: ("外卖", "美团", "饿了么", "奶茶", "咖啡", "黄焖鸡"),
    TaskType.TRAVEL: ("高铁", "火车", "机票", "航班", "机场", "酒店"),
    TaskType.CALENDAR: ("日程", "会议", "日历", "预约"),
    TaskType.MESSAGING: ("微信", "消息", "聊天", "短信", "群"),
    TaskType.SHOPPING: ("淘宝", "京东", "拼多多", "购物车"),
    TaskType.PAYMENT: ("转账", "红包", "收款", "还款", "扫码"),
    TaskType.FILE: ("文件", "文档", "简历", "pdf"),
    TaskType.SYSTEM: ("设置", "蓝牙", "wifi", "勿扰"),
}

_SUMMARY_TEMPLATES: dict[str, str] = {
    TaskType.FOOD: "用户当前要处理外卖场景，首轮应先整理商品目标、筛选条件和停止边界。",
    TaskType.TRAVEL: "用户当前要处理出行场景，首轮应先整理路线目标、时间约束和候选范围。",
    TaskType.CALENDAR: "用户当前要处理日程场景，首轮应先整理事件内容、时间信息和修改目标。",
    TaskType.MESSAGING: "用户当前要处理消息场景，首轮应先整理联系人、消息目的和发送边界。",
    TaskType.SHOPPING: "用户当前要处理购物场景，首轮应先整理目标商品、筛选条件和提交边界。",
    TaskType.PAYMENT: "用户当前要处理支付场景，首轮应先整理对象、金额和动作边界。",
    TaskType.FILE: "用户当前要处理文件场景，首轮应先整理目标文件、操作类型和交付对象。",
    TaskType.SYSTEM: "用户当前要处理系统设置场景，首轮应先整理目标开关、配置项和期望状态。",
    TaskType.AGENT: "用户当前提出的是通用任务，首轮应先整理目标、限制条件和交付边界。",
}

_MISSING_INFO_RULES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    TaskType.FOOD: (
        ("未明确商品类型", ("饭", "面", "奶茶", "咖啡", "汉堡", "火锅", "黄焖鸡")),
        ("未明确预算范围", ("元", "预算", "便宜", "贵", "性价比")),
    ),
    TaskType.TRAVEL: (
        ("未明确目的地", ("去", "到", "飞", "到达")),
        ("未明确出行时间", ("今天", "明天", "后天", "点", "号", "周")),
    ),
    TaskType.CALENDAR: (
        ("未明确事件内容", ("会议", "提醒", "日程", "预约", "待办")),
        ("未明确时间信息", ("今天", "明天", "后天", "点", "号", "周")),
    ),
    TaskType.MESSAGING: (
        ("未明确联系人", ("给", "发给", "回复", "@")),
        ("未明确消息内容", ("说", "消息", "内容", "通知")),
    ),
    TaskType.SHOPPING: (
        ("未明确商品类型", ("买", "耳机", "手机", "衣服", "鞋", "商品")),
        ("未明确筛选条件", ("预算", "元", "颜色", "型号", "品牌")),
    ),
    TaskType.PAYMENT: (
        ("未明确收付款对象", ("给", "向", "收款码", "商家")),
        ("未明确金额", ("元", "块", "金额")),
    ),
    TaskType.FILE: (
        ("未明确目标文件", ("文件", "文档", "简历", "图片", "pdf")),
        ("未明确操作类型", ("发送", "分享", "打开", "编辑", "保存")),
    ),
    TaskType.SYSTEM: (
        ("未明确系统功能项", ("蓝牙", "wifi", "亮度", "勿扰", "定位", "权限")),
    ),
}


@dataclass(slots=True)
class CompiledTask:
    """Stable task compilation result."""

    raw_query: str
    task_type: str
    task_summary: str
    plan_steps: list[str]
    missing_info: list[str]
    retrieval_hints: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _infer_task_type(normalized_query: str, app_hint: str | None = None) -> TaskType:
    text = normalized_query
    if app_hint:
        text = f"{text} {normalize_query(app_hint)}"

    scores: Counter[TaskType] = Counter()
    for task_type, keywords in _TASK_RULES:
        for keyword in keywords:
            if keyword in text:
                scores[task_type] += text.count(keyword)

    for task_type, anchors in _TASK_ANCHORS.items():
        for anchor in anchors:
            if anchor in text:
                scores[task_type] += 2

    if scores:
        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], _task_type_priority(item[0])),
        )
        return ranked[0][0]

    return TaskType.AGENT


def _task_type_priority(task_type: TaskType) -> int:
    priority = {
        TaskType.PAYMENT: 0,
        TaskType.SHOPPING: 1,
        TaskType.MESSAGING: 2,
        TaskType.TRAVEL: 3,
        TaskType.FOOD: 4,
        TaskType.CALENDAR: 5,
        TaskType.FILE: 6,
        TaskType.SYSTEM: 7,
        TaskType.AGENT: 8,
    }
    return priority[task_type]


def _infer_missing_info(task_type: str, normalized_query: str) -> list[str]:
    missing: list[str] = []
    for label, keywords in _MISSING_INFO_RULES.get(task_type, ()):
        if not any(keyword in normalized_query for keyword in keywords):
            missing.append(label)
    return missing


_APP_KEYWORDS: tuple[str, ...] = (
    "美团",
    "饿了么",
    "微信",
    "QQ",
    "支付宝",
    "淘宝",
    "京东",
    "拼多多",
    "滴滴",
    "高德地图",
    "12306",
    "日历",
    "设置",
)

_TARGET_KEYWORDS: dict[TaskType, tuple[str, ...]] = {
    TaskType.FOOD: ("黄焖鸡", "奶茶", "咖啡", "汉堡", "火锅", "早餐", "粥", "面"),
    TaskType.TRAVEL: ("高铁", "火车", "机票", "航班", "酒店", "出租车", "专车"),
    TaskType.CALENDAR: ("会议", "提醒", "预约", "日程", "待办"),
    TaskType.MESSAGING: ("微信群", "群", "短信", "消息"),
    TaskType.SHOPPING: ("耳机", "手机", "衣服", "鞋", "鼠标", "充电宝", "扩展坞", "防晒霜"),
    TaskType.PAYMENT: ("转账", "付款", "收款", "红包"),
    TaskType.FILE: ("简历", "文件", "文档", "图片", "pdf", "word", "表格"),
    TaskType.SYSTEM: ("蓝牙", "wifi", "亮度", "勿扰", "定位", "权限"),
}

_BUDGET_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(元|块)")


def _append_once(target: list[str], value: str | None) -> None:
    if value and value not in target:
        target.append(value)


def _extract_apps(raw_query: str, normalized_query: str, app_hint: str | None) -> list[str]:
    apps: list[str] = []
    if app_hint:
        _append_once(apps, app_hint.strip())
    for app in _APP_KEYWORDS:
        if normalize_query(app) in normalized_query or app in raw_query:
            _append_once(apps, app)
    return apps


def _extract_targets(task_type: TaskType, raw_query: str, normalized_query: str) -> list[str]:
    targets: list[str] = []
    for keyword in _TARGET_KEYWORDS.get(task_type, ()):
        if normalize_query(keyword) in normalized_query or keyword in raw_query:
            _append_once(targets, keyword)
    return targets


def _extract_constraints(raw_query: str, normalized_query: str) -> list[str]:
    constraints: list[str] = []

    if "附近" in normalized_query:
        constraints.append("附近")
    if "评分高" in normalized_query or ("评分" in normalized_query and "高" in normalized_query):
        constraints.append("评分高")
    if "性价比" in normalized_query:
        constraints.append("性价比优先")
    if "便宜" in normalized_query:
        constraints.append("价格偏低")

    for taste in ("清淡", "少辣", "微辣", "不辣", "少冰", "去冰", "不要香菜", "无糖"):
        if normalize_query(taste) in normalized_query:
            constraints.append(taste)

    budget_match = _BUDGET_RE.search(raw_query)
    if budget_match:
        constraints.append(f"预算{budget_match.group(1)}{budget_match.group(2)}")

    return dedupe_hints(constraints)


def _extract_boundaries(normalized_query: str) -> list[str]:
    boundaries: list[str] = []
    if any(token in normalized_query for token in ("先别下单", "先不要下单", "不要下单", "别下单")):
        boundaries.append("不执行下单")
    if any(token in normalized_query for token in ("先别发送", "先不要发送", "不要发送", "别发送", "先别发")):
        boundaries.append("不直接发送")
    if any(token in normalized_query for token in ("先别支付", "先不要支付", "不要支付", "别支付")):
        boundaries.append("不执行支付")
    if any(token in normalized_query for token in ("先看看", "先看下", "仅浏览", "先浏览", "先搜索")):
        boundaries.append("先停留在浏览阶段")
    return dedupe_hints(boundaries)


def _extract_semantic_slots(
    task_type: TaskType,
    raw_query: str,
    normalized_query: str,
    app_hint: str | None,
) -> dict[str, list[str]]:
    return {
        "apps": _extract_apps(raw_query, normalized_query, app_hint),
        "targets": _extract_targets(task_type, raw_query, normalized_query),
        "constraints": _extract_constraints(raw_query, normalized_query),
        "boundaries": _extract_boundaries(normalized_query),
    }


_CLAUSE_CONNECTORS: tuple[str, ...] = (
    "然后",
    "接着",
    "随后",
    "之后",
    "最后",
    "再去",
    "再到",
    "再打开",
    "并去",
    "并打开",
)


def _normalize_clause_text(text: str) -> str:
    normalized = text.strip("，。；;、 \n\t")
    for connector in _CLAUSE_CONNECTORS:
        if normalized.startswith(connector):
            normalized = normalized[len(connector) :].strip("，。；;、 \n\t")
    return normalized


def _extract_task_clauses(raw_query: str) -> list[str]:
    normalized = raw_query.strip()
    if not normalized:
        return []

    for connector in _CLAUSE_CONNECTORS:
        normalized = normalized.replace(connector, f"\n{connector}")

    for token in ("，", "。", "；", ";"):
        normalized = normalized.replace(token, "\n")

    clauses: list[str] = []
    for chunk in normalized.splitlines():
        clause = _normalize_clause_text(chunk)
        if len(clause) >= 2:
            clauses.append(clause)
    return clauses


def _compose_constraint_text(constraints: list[str]) -> str:
    if not constraints:
        return ""
    return f"，优先满足{'、'.join(constraints)}"


def _compose_boundary_text(boundaries: list[str]) -> str:
    if not boundaries:
        return ""
    return f"，并保持{'、'.join(boundaries)}"


def _template_plan_steps(task_type: TaskType, semantic_slots: dict[str, list[str]]) -> list[str]:
    apps = semantic_slots["apps"]
    targets = semantic_slots["targets"]
    constraints = semantic_slots["constraints"]
    boundaries = semantic_slots["boundaries"]

    app_prefix = f"打开{apps[0]}并" if apps else ""
    target_text = "、".join(targets) if targets else "目标事项"
    constraint_text = _compose_constraint_text(constraints)
    boundary_text = _compose_boundary_text(boundaries)

    if task_type == TaskType.FOOD:
        return [
            f"{app_prefix}进入外卖搜索场景".strip(),
            f"围绕{target_text}执行搜索和筛选{constraint_text}".strip(),
            f"浏览候选结果{boundary_text}".strip("，"),
        ]
    if task_type == TaskType.TRAVEL:
        return [
            f"{app_prefix}进入出行服务场景".strip(),
            f"围绕{target_text}整理候选方案{constraint_text}".strip(),
            f"比较候选方案并继续推进{boundary_text}".strip("，"),
        ]
    if task_type == TaskType.MESSAGING:
        return [
            f"{app_prefix}进入消息沟通场景".strip(),
            f"定位{target_text}相关会话或联系人".strip(),
            f"准备消息动作{boundary_text}".strip("，"),
        ]
    if task_type == TaskType.SHOPPING:
        return [
            f"{app_prefix}进入购物搜索场景".strip(),
            f"围绕{target_text}筛选候选商品{constraint_text}".strip(),
            f"浏览候选商品并继续推进{boundary_text}".strip("，"),
        ]
    if task_type == TaskType.PAYMENT:
        return [
            f"{app_prefix}进入支付场景".strip(),
            f"确认{target_text}相关对象与金额".strip(),
            f"准备支付动作{boundary_text}".strip("，"),
        ]
    if task_type == TaskType.FILE:
        return [
            f"{app_prefix}进入文件处理场景".strip(),
            f"定位{target_text}相关文件或内容".strip(),
            f"准备文件操作{boundary_text}".strip("，"),
        ]
    if task_type == TaskType.SYSTEM:
        return [
            f"{app_prefix}进入系统设置场景".strip(),
            f"定位{target_text}相关配置项".strip(),
            f"调整设置并确认结果{boundary_text}".strip("，"),
        ]
    return [
        "明确当前任务的目标场景",
        f"围绕{target_text}继续推进任务",
    ]


def _merge_boundary_clause(plan_steps: list[str], clause: str) -> bool:
    if not plan_steps:
        return False

    boundary_map = {
        "先别下单": "不执行下单",
        "先不要下单": "不执行下单",
        "不要下单": "不执行下单",
        "别下单": "不执行下单",
        "先别发送": "不直接发送",
        "先不要发送": "不直接发送",
        "不要发送": "不直接发送",
        "别发送": "不直接发送",
        "先别支付": "不执行支付",
        "先不要支付": "不执行支付",
        "不要支付": "不执行支付",
        "别支付": "不执行支付",
    }
    for raw_boundary, normalized_boundary in boundary_map.items():
        if raw_boundary in clause:
            if normalized_boundary not in plan_steps[-1]:
                plan_steps[-1] = f"{plan_steps[-1]}，并保持{normalized_boundary}"
            return True
    return False


def _build_plan_steps(
    task_type: TaskType,
    raw_query: str,
    semantic_slots: dict[str, list[str]],
) -> list[str]:
    clauses = _extract_task_clauses(raw_query)
    plan_steps: list[str] = []

    if len(clauses) >= 2:
        for clause in clauses[:6]:
            if _merge_boundary_clause(plan_steps, clause):
                continue
            plan_steps.append(clause)

    if not plan_steps:
        plan_steps = _template_plan_steps(task_type, semantic_slots)

    deduped: list[str] = []
    seen: set[str] = set()
    for step in plan_steps:
        normalized_step = step.strip()
        if not normalized_step or normalized_step in seen:
            continue
        seen.add(normalized_step)
        deduped.append(normalized_step)
        if len(deduped) == 6:
            break
    return deduped


def compile_task(
    raw_query: str,
    app_hint: str | None = None,
) -> dict[str, object]:
    """Compile a free-form user request into a stable first-turn task spec."""
    normalized_query = normalize_query(raw_query)
    if not normalized_query:
        missing_info = ["用户原始需求为空"]
        return CompiledTask(
            raw_query=raw_query,
            task_type=TaskType.AGENT.value,
            task_summary=_SUMMARY_TEMPLATES[TaskType.AGENT] + " 当前仍需用户补充明确目标。",
            plan_steps=["先明确要处理的目标。"],
            missing_info=missing_info,
            retrieval_hints=dedupe_hints(retrieval_hints_for_task_type(TaskType.AGENT.value)),
        ).to_dict()

    task_type = _infer_task_type(normalized_query, app_hint)
    missing_info = _infer_missing_info(task_type.value, normalized_query)
    semantic_slots = _extract_semantic_slots(task_type, raw_query, normalized_query, app_hint)
    task_summary = _SUMMARY_TEMPLATES[task_type]
    if missing_info:
        task_summary = f"{task_summary} 当前仍缺少：{'；'.join(missing_info)}。"
    compiled = CompiledTask(
        raw_query=raw_query,
        task_type=task_type.value,
        task_summary=task_summary,
        plan_steps=_build_plan_steps(task_type, raw_query, semantic_slots),
        missing_info=missing_info,
        retrieval_hints=dedupe_hints(retrieval_hints_for_task_type(task_type.value)),
    )
    return compiled.to_dict()
