#!/usr/bin/env python3
"""Rule-based evaluation for planner outputs."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_TESTSET = PROJECT_ROOT / "reports" / "taskspec_testset.json"
DEFAULT_OUTPUTS = PROJECT_ROOT / "reports" / "plan_testset_outputs.json"
DEFAULT_EVAL_PREFIX = PROJECT_ROOT / "reports" / "plan_eval_results"

# Keep this list aligned with the mainstream Chinese Android apps already
# declared in phone_agent/config/apps.py, but avoid English aliases/system apps.
APP_KEYWORDS: tuple[str, ...] = (
    "微信",
    "QQ",
    "短信",
    "通讯录",
    "微博",
    "淘宝",
    "京东",
    "拼多多",
    "小红书",
    "豆瓣",
    "知乎",
    "高德地图",
    "百度地图",
    "美团",
    "大众点评",
    "饿了么",
    "肯德基",
    "携程",
    "铁路12306",
    "12306",
    "去哪儿",
    "去哪儿旅行",
    "滴滴",
    "滴滴出行",
    "哔哩哔哩",
    "抖音",
    "快手",
    "腾讯视频",
    "爱奇艺",
    "优酷视频",
    "芒果TV",
    "红果短剧",
    "网易云音乐",
    "QQ音乐",
    "汽水音乐",
    "喜马拉雅",
    "番茄小说",
    "七猫免费小说",
    "飞书",
    "QQ邮箱",
    "豆包",
    "Keep",
    "美柚",
    "腾讯新闻",
    "今日头条",
    "贝壳找房",
    "安居客",
    "同花顺",
    "支付宝",
    "日历",
)

ENTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[“\"']([^”\"']+)[”\"']"),
    re.compile(r"(?:给|联系|通知)([^，。；、“”\"' ]{1,12})"),
    re.compile(r"(\d+(?:\.\d+)?\s*(?:元|块|分钟|小时|点|天|月|周))"),
)

EXECUTION_RESIDUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"do\(action=", re.IGNORECASE),
    re.compile(r"finish\(message=", re.IGNORECASE),
    re.compile(r"<finish>", re.IGNORECASE),
    re.compile(r"\bLaunch\b", re.IGNORECASE),
    re.compile(r"\bTap\b", re.IGNORECASE),
    re.compile(r"\bType\b", re.IGNORECASE),
    re.compile(r"\bSwipe\b", re.IGNORECASE),
)

FOCUS_KEYWORD_GROUPS: dict[str, tuple[str, ...]] = {
    "search": ("搜索", "检索", "查找", "查", "找", "浏览", "查看"),
    "contact": ("联系人", "聊天", "会话", "群", "消息", "通知"),
    "budget": ("预算", "元", "块", "价格", "费用", "多少钱", "以内", "左右"),
    "time": ("今天", "明天", "周末", "上午", "下午", "分钟", "小时", "点", "时间"),
    "filter": ("筛选", "评分", "评价", "评论", "高分", "附近", "适合", "类型", "条件"),
    "taste": ("少辣", "微辣", "不辣", "清淡", "口味", "甜", "咸", "酸", "辣"),
    "boundary": ("不", "暂不", "先不", "先别", "暂停", "停在"),
    "cross_app": tuple(APP_KEYWORDS),
    "media": ("播放", "歌单", "歌手", "节目", "热榜", "热门", "继续播放"),
    "route": ("路线", "地铁", "导航", "车站", "目的地", "出发", "到达"),
    "people": ("一人", "两人", "三人", "单人", "双人", "多人", "人数"),
    "branch": ("如果", "若", "有则", "没有则", "如有", "如无"),
    "extract": ("整理", "提取", "抽取", "提炼", "汇总", "记录", "常被提及"),
    "logistics": ("物流", "快递", "账单", "步数", "收藏", "购物车"),
}

FOCUS_TYPE_MAP: dict[str, tuple[str, ...]] = {
    "联系人": ("contact",),
    "群聊": ("contact",),
    "群消息": ("contact",),
    "消息": ("contact",),
    "通知": ("contact",),
    "搜索": ("search",),
    "检索": ("search",),
    "查看": ("search",),
    "读取": ("search",),
    "预算": ("budget",),
    "价格": ("budget",),
    "费用": ("budget",),
    "时间": ("time",),
    "日期": ("time",),
    "时长": ("time",),
    "口味": ("taste",),
    "筛选": ("filter",),
    "评分": ("filter",),
    "评价": ("filter",),
    "条件": ("filter",),
    "平台": ("filter",),
    "店铺": ("filter",),
    "餐厅": ("filter",),
    "人数": ("people",),
    "边界": ("boundary",),
    "停止": ("boundary",),
    "收口": ("boundary",),
    "保持": ("boundary",),
    "控制": ("boundary",),
    "条件分支": ("branch",),
    "跨App": ("cross_app",),
    "跨场景": ("cross_app",),
    "回流": ("cross_app",),
    "承接": ("cross_app",),
    "延续": ("cross_app",),
    "汇总": ("cross_app",),
    "衔接": ("cross_app",),
    "社区信息抽取": ("extract",),
    "播放": ("media",),
    "歌单": ("media",),
    "歌手": ("media",),
    "节目": ("media",),
    "热榜": ("media",),
    "热门": ("media",),
    "路线": ("route",),
    "公共交通": ("route",),
    "目的地": ("route",),
    "车票": ("route",),
    "估算": ("route", "budget", "time"),
    "物流": ("logistics",),
    "账单": ("logistics",),
    "购物车": ("logistics",),
    "收藏": ("logistics",),
    "步数": ("logistics",),
}


def build_parser() -> argparse.ArgumentParser:
    """Build the evaluation CLI."""

    parser = argparse.ArgumentParser(description="Evaluate planner outputs with rule-based metrics")
    parser.add_argument("--testset", type=str, default=str(DEFAULT_TESTSET), help="Input testset JSON path")
    parser.add_argument("--outputs", type=str, default=str(DEFAULT_OUTPUTS), help="Collected planner outputs JSON path")
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=str(DEFAULT_EVAL_PREFIX),
        help="Evaluation output path prefix without extension",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""

    return build_parser().parse_args(argv)


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_testset_index(testset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index the testset by case id."""

    index: dict[str, dict[str, Any]] = {}
    for category in testset.get("categories", []):
        for item in category.get("short_chain_tasks", []):
            index[str(item.get("case_id", ""))] = {
                "case_id": str(item.get("case_id", "")),
                "chain_type": str(item.get("chain_type", "short")),
                "category_id": str(category.get("category_id", "")),
                "scene": str(category.get("name_zh", category.get("category_id", ""))),
                "title": "",
                "task": str(item.get("task", "")),
                "expected_complexity": str(item.get("expected_complexity", "")),
                "planning_focus": [str(value) for value in item.get("planning_focus", [])],
            }
    for item in testset.get("long_chain_tasks", []):
        index[str(item.get("case_id", ""))] = {
            "case_id": str(item.get("case_id", "")),
            "chain_type": str(item.get("chain_type", "long")),
            "category_id": "long_chain_tasks",
            "scene": str(item.get("title", "长链任务")),
            "title": str(item.get("title", "")),
            "task": str(item.get("task", "")),
            "expected_complexity": str(item.get("expected_complexity", "")),
            "planning_focus": [str(value) for value in item.get("planning_focus", [])],
        }
    return index


def evaluate_cases(outputs_payload: dict[str, Any], testset_index: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate every collected planner output."""

    evaluated: list[dict[str, Any]] = []
    for result in outputs_payload.get("results", []):
        case_id = str(result.get("case_id", ""))
        merged = dict(testset_index.get(case_id, {}))
        merged.update(result)
        evaluated.append(evaluate_case(merged))
    return evaluated


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run rule-based evaluation over a single case."""

    task = str(case.get("task", ""))
    raw_output = str(case.get("planner_raw_output", ""))
    chain_type = str(case.get("chain_type", "short"))
    planning_focus = [str(value) for value in case.get("planning_focus", [])]

    format_metrics = evaluate_format(raw_output, chain_type)
    focus_metrics = evaluate_planning_focus(planning_focus, raw_output)
    entity_metrics = evaluate_entities(task, raw_output)
    cross_app_coverage = evaluate_cross_app_coverage(task, raw_output)
    execution_residue = detect_execution_residue(raw_output)

    return {
        "case_id": str(case.get("case_id", "")),
        "chain_type": chain_type,
        "category_id": str(case.get("category_id", "")),
        "scene": str(case.get("scene", "")),
        "title": str(case.get("title", "")),
        "task": task,
        "expected_complexity": str(case.get("expected_complexity", "")),
        "planning_focus": planning_focus,
        "planner_raw_output": raw_output,
        "status": str(case.get("status", "unknown")),
        "error_message": str(case.get("error_message", "")),
        "time_to_first_token": case.get("time_to_first_token"),
        "total_time": case.get("total_time"),
        **format_metrics,
        **focus_metrics,
        **entity_metrics,
        "cross_app_coverage": cross_app_coverage,
        "redundant_execution_residue": execution_residue,
    }


def evaluate_format(raw_output: str, chain_type: str) -> dict[str, Any]:
    """Evaluate plan block and numbered step formatting."""

    text = raw_output.strip()
    start_count = text.count("<plan>")
    end_count = text.count("</plan>")
    starts_with_plan_tag = text.startswith("<plan>")
    ends_with_plan_tag = text.endswith("</plan>")
    single_plan_block = start_count == 1 and end_count == 1 and text.find("<plan>") < text.rfind("</plan>")
    body = _extract_plan_body(text)
    step_lines = _extract_numbered_steps(body or text)
    step_count = len(step_lines)
    numbered_steps_valid = step_count > 0
    errors: list[str] = []
    if not starts_with_plan_tag:
        errors.append("missing_open_tag_prefix")
    if not ends_with_plan_tag:
        errors.append("missing_close_tag_suffix")
    if not single_plan_block:
        errors.append("invalid_plan_block_count")
    if not numbered_steps_valid:
        errors.append("missing_numbered_steps")

    return {
        "starts_with_plan_tag": starts_with_plan_tag,
        "ends_with_plan_tag": ends_with_plan_tag,
        "single_plan_block": single_plan_block,
        "numbered_steps_valid": numbered_steps_valid,
        "step_count": step_count,
        "format_valid": not errors,
        "format_error": ";".join(errors),
    }


def _extract_plan_body(text: str) -> str:
    match = re.search(r"<plan>(.*?)</plan>", text, flags=re.DOTALL)
    if not match:
        return ""
    return match.group(1).strip()


def _extract_numbered_steps(text: str) -> list[str]:
    steps: list[str] = []
    for line in text.splitlines():
        match = re.match(r"\s*\d+\.\s*(.+?)\s*$", line)
        if match:
            steps.append(match.group(1))
    return steps


def evaluate_planning_focus(planning_focus: list[str], raw_output: str) -> dict[str, Any]:
    """Evaluate whether planning focus cues appear in the output."""

    hits = 0
    for focus in planning_focus:
        if _planning_focus_hit(focus, raw_output):
            hits += 1

    total = len(planning_focus)
    hit_rate = hits / total if total else None
    return {
        "planning_focus_hit_count": hits,
        "planning_focus_total": total,
        "planning_focus_hit_rate": hit_rate,
    }


def _planning_focus_hit(focus: str, raw_output: str) -> bool:
    groups: list[str] = []
    for token, mapped_groups in FOCUS_TYPE_MAP.items():
        if token in focus:
            groups.extend(mapped_groups)
    if not groups:
        return focus in raw_output
    for group in groups:
        keywords = FOCUS_KEYWORD_GROUPS[group]
        if any(keyword in raw_output for keyword in keywords):
            return True
    return False


def evaluate_entities(task: str, raw_output: str) -> dict[str, Any]:
    """Evaluate whether key entities from the task are preserved in the output."""

    entities = extract_entities(task)
    hits = 0
    for entity in entities:
        if entity and entity in raw_output:
            hits += 1

    total = len(entities)
    hit_rate = hits / total if total else None
    return {
        "entity_hit_count": hits,
        "entity_total": total,
        "entity_hit_rate": hit_rate,
    }


def extract_entities(task: str) -> list[str]:
    """Extract simple rule-based entities from a task."""

    entities: list[str] = []
    for app in APP_KEYWORDS:
        if app in task and app not in entities:
            entities.append(app)

    for pattern in ENTITY_PATTERNS:
        for match in pattern.findall(task):
            value = match.strip()
            if value and value not in entities:
                entities.append(value)

    return entities


def evaluate_cross_app_coverage(task: str, raw_output: str) -> float | None:
    """Measure how many task apps are explicitly covered by the output."""

    task_apps = [app for app in APP_KEYWORDS if app in task]
    if len(task_apps) <= 1:
        return None

    covered = sum(1 for app in task_apps if app in raw_output)
    return covered / len(task_apps)


def detect_execution_residue(raw_output: str) -> bool:
    """Detect execution-oriented residue inside planner output."""

    return any(pattern.search(raw_output) for pattern in EXECUTION_RESIDUE_PATTERNS)


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build aggregate rule-based evaluation summary."""

    total = len(results)
    format_invalid = [item for item in results if not item.get("format_valid")]
    ends_valid = [item for item in results if item.get("ends_with_plan_tag")]
    numbered_valid = [item for item in results if item.get("numbered_steps_valid")]
    residue_cases = [item for item in results if item.get("redundant_execution_residue")]

    focus_rates = _collect_ratio_metric(results, "planning_focus_hit_rate")
    entity_rates = _collect_ratio_metric(results, "entity_hit_rate")
    coverage_rates = _collect_ratio_metric(results, "cross_app_coverage")
    ttft_values = _collect_numeric_metric(results, "time_to_first_token")
    total_time_values = _collect_numeric_metric(results, "total_time")

    return {
        "case_count": total,
        "format_error_rate": _safe_divide(len(format_invalid), total),
        "closure_tag_pass_rate": _safe_divide(len(ends_valid), total),
        "numbered_steps_pass_rate": _safe_divide(len(numbered_valid), total),
        "avg_planning_focus_hit_rate": _safe_mean(focus_rates),
        "avg_entity_hit_rate": _safe_mean(entity_rates),
        "long_chain_coverage_rate": _safe_mean(coverage_rates),
        "execution_residue_rate": _safe_divide(len(residue_cases), total),
        "avg_ttft": _safe_mean(ttft_values),
        "p50_ttft": _safe_percentile(ttft_values, 0.50),
        "p90_ttft": _safe_percentile(ttft_values, 0.90),
        "avg_total_time": _safe_mean(total_time_values),
        "p50_total_time": _safe_percentile(total_time_values, 0.50),
        "p90_total_time": _safe_percentile(total_time_values, 0.90),
    }


def _collect_numeric_metric(results: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for item in results:
        value = item.get(key)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _collect_ratio_metric(results: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for item in results:
        value = item.get(key)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _safe_divide(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


def _safe_percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def build_payload(
    *,
    outputs_path: str | Path,
    testset_path: str | Path,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the evaluation JSON payload."""

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_testset": str(Path(testset_path)),
        "source_outputs": str(Path(outputs_path)),
        "summary": build_summary(results),
        "results": results,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a markdown evaluation report."""

    summary = payload["summary"]
    results = payload["results"]
    format_failures = [item for item in results if not item.get("format_valid")]
    residue_cases = [item for item in results if item.get("redundant_execution_residue")]
    low_focus_cases = [
        item
        for item in results
        if isinstance(item.get("planning_focus_hit_rate"), (int, float))
        and float(item["planning_focus_hit_rate"]) < 0.5
    ]
    low_entity_cases = [
        item
        for item in results
        if isinstance(item.get("entity_hit_rate"), (int, float))
        and float(item["entity_hit_rate"]) < 0.5
    ]

    lines = [
        "# Planner Evaluation Results",
        "",
        f"- Generated At: {payload['generated_at']}",
        f"- Source Outputs: {payload['source_outputs']}",
        f"- Source Testset: {payload['source_testset']}",
        f"- Case Count: {summary['case_count']}",
        f"- Format Error Rate: {_format_ratio(summary['format_error_rate'])}",
        f"- Closure Tag Pass Rate: {_format_ratio(summary['closure_tag_pass_rate'])}",
        f"- Numbered Steps Pass Rate: {_format_ratio(summary['numbered_steps_pass_rate'])}",
        f"- Avg Planning Focus Hit Rate: {_format_ratio(summary['avg_planning_focus_hit_rate'])}",
        f"- Avg Entity Hit Rate: {_format_ratio(summary['avg_entity_hit_rate'])}",
        f"- Long Chain Coverage Rate: {_format_ratio(summary['long_chain_coverage_rate'])}",
        f"- Execution Residue Rate: {_format_ratio(summary['execution_residue_rate'])}",
        f"- Avg TTFT: {_format_seconds(summary['avg_ttft'])}",
        f"- P50 TTFT: {_format_seconds(summary['p50_ttft'])}",
        f"- P90 TTFT: {_format_seconds(summary['p90_ttft'])}",
        f"- Avg Total Time: {_format_seconds(summary['avg_total_time'])}",
        f"- P50 Total Time: {_format_seconds(summary['p50_total_time'])}",
        f"- P90 Total Time: {_format_seconds(summary['p90_total_time'])}",
        "",
        "## Format Failures",
        "",
    ]

    lines.extend(_render_case_section(format_failures))
    lines.extend(["## Execution Residue", ""])
    lines.extend(_render_case_section(residue_cases))
    lines.extend(["## Low Planning Focus Hit Rate", ""])
    lines.extend(_render_case_section(low_focus_cases))
    lines.extend(["## Low Entity Hit Rate", ""])
    lines.extend(_render_case_section(low_entity_cases))
    return "\n".join(lines).rstrip() + "\n"


def _render_case_section(results: list[dict[str, Any]]) -> list[str]:
    if not results:
        return ["- none", ""]

    lines: list[str] = []
    for item in results:
        lines.extend(
            [
                f"### Case {item['case_id']}",
                "",
                f"- Task: {item['task']}",
                f"- Format Error: {item.get('format_error') or '-'}",
                f"- Planning Focus Hit Rate: {_format_ratio(item.get('planning_focus_hit_rate'))}",
                f"- Entity Hit Rate: {_format_ratio(item.get('entity_hit_rate'))}",
                f"- Cross App Coverage: {_format_ratio(item.get('cross_app_coverage'))}",
                f"- Execution Residue: {item.get('redundant_execution_residue')}",
                "",
                "```text",
                str(item.get("planner_raw_output", ""))[:800],
                "```",
                "",
            ]
        )
    return lines


def _format_ratio(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    return f"{float(value):.2%}"


def _format_seconds(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    return f"{float(value):.3f}s"


def write_outputs(payload: dict[str, Any], output_prefix: str | Path) -> tuple[Path, Path]:
    """Write evaluation JSON and markdown files."""

    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    """Run rule-based evaluation over collected planner outputs."""

    args = parse_args(argv)
    testset = load_json(args.testset)
    outputs = load_json(args.outputs)
    index = build_testset_index(testset)
    results = evaluate_cases(outputs, index)
    payload = build_payload(
        outputs_path=args.outputs,
        testset_path=args.testset,
        results=results,
    )
    json_path, md_path = write_outputs(payload, args.output_prefix)
    print(f"Wrote evaluation JSON: {json_path}")
    print(f"Wrote evaluation Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
