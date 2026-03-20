#!/usr/bin/env python3
"""Batch-run planner output collection over the TaskSpec testset."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phone_agent.compiler.planner_client import PlannerClient, build_deepseek_plan_model_config
from phone_agent.env_loader import load_local_env
from phone_agent.model import ModelConfig

DEFAULT_INPUT = PROJECT_ROOT / "reports" / "taskspec_testset.json"
DEFAULT_OUTPUT_PREFIX = PROJECT_ROOT / "reports" / "plan_testset_outputs"


def build_parser() -> argparse.ArgumentParser:
    """Build the batch runner CLI."""

    parser = argparse.ArgumentParser(
        description="Run planner-only generation across the TaskSpec testset",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_INPUT),
        help="Input testset JSON path",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=str(DEFAULT_OUTPUT_PREFIX),
        help="Output path prefix without extension",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""

    return build_parser().parse_args(argv)


def load_testset(input_path: str | Path) -> dict[str, Any]:
    """Load the TaskSpec testset JSON file."""

    path = Path(input_path)
    return json.loads(path.read_text(encoding="utf-8"))


def collect_cases(testset: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten short-chain and long-chain cases into a single list."""

    cases: list[dict[str, Any]] = []

    for category in testset.get("categories", []):
        category_id = str(category.get("category_id", ""))
        scene = str(category.get("name_zh", category_id))
        for item in category.get("short_chain_tasks", []):
            cases.append(
                {
                    "case_id": str(item.get("case_id", "")),
                    "chain_type": str(item.get("chain_type", "short")),
                    "category_id": category_id,
                    "scene": scene,
                    "title": "",
                    "task": str(item.get("task", "")),
                    "expected_complexity": str(item.get("expected_complexity", "")),
                    "planning_focus": [str(value) for value in item.get("planning_focus", [])],
                }
            )

    for item in testset.get("long_chain_tasks", []):
        title = str(item.get("title", ""))
        cases.append(
            {
                "case_id": str(item.get("case_id", "")),
                "chain_type": str(item.get("chain_type", "long")),
                "category_id": "long_chain_tasks",
                "scene": title or "长链任务",
                "title": title,
                "task": str(item.get("task", "")),
                "expected_complexity": str(item.get("expected_complexity", "")),
                "planning_focus": [str(value) for value in item.get("planning_focus", [])],
            }
        )

    return cases


def build_model_config() -> ModelConfig:
    """Build the dedicated DeepSeek planner config for batch runs."""

    return build_deepseek_plan_model_config(
        lang=os.getenv("PHONE_AGENT_LANG", ModelConfig().lang),
    )


def run_cases(cases: list[dict[str, Any]], planner_client: PlannerClient) -> list[dict[str, Any]]:
    """Collect raw planner output for every case."""

    results: list[dict[str, Any]] = []

    for case in cases:
        raw_output = ""
        status = "ok"
        error_message = ""
        time_to_first_token: float | None = None
        total_time: float | None = None

        try:
            planner_result = planner_client.plan(
                raw_query=case["task"],
                preference_texts=[],
                fallback_plan=[],
            )
            raw_output = getattr(planner_result, "raw_content", "") or ""
            time_to_first_token = getattr(planner_result, "time_to_first_token", None)
            total_time = getattr(planner_result, "total_time", None)
            if not raw_output.strip():
                status = "empty"
        except Exception as exc:
            status = "error"
            error_message = str(exc)

        results.append(
            {
                "case_id": case["case_id"],
                "chain_type": case["chain_type"],
                "category_id": case["category_id"],
                "scene": case["scene"],
                "title": case["title"],
                "task": case["task"],
                "expected_complexity": case["expected_complexity"],
                "planning_focus": case["planning_focus"],
                "planner_raw_output": raw_output,
                "status": status,
                "error_message": error_message,
                "time_to_first_token": time_to_first_token,
                "total_time": total_time,
            }
        )

    return results


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build aggregate status and timing summary for the collected results."""

    status_counts = Counter(str(item.get("status", "unknown")) for item in results)
    ttft_values = _collect_numeric_metric(results, "time_to_first_token")
    total_time_values = _collect_numeric_metric(results, "total_time")
    return {
        "ok_count": status_counts.get("ok", 0),
        "empty_count": status_counts.get("empty", 0),
        "error_count": status_counts.get("error", 0),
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


def build_json_payload(
    *,
    input_path: str | Path,
    model_config: ModelConfig,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the persisted JSON payload."""

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_testset": str(Path(input_path)),
        "model": model_config.model_name,
        "base_url": model_config.base_url,
        "case_count": len(results),
        "summary": build_summary(results),
        "results": results,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a human-readable markdown report from the JSON payload."""

    results = list(payload.get("results", []))
    status_counts = Counter(str(item.get("status", "unknown")) for item in results)
    summary = payload.get("summary", {})

    lines = [
        "# Planner Testset Outputs",
        "",
        f"- Generated At: {payload['generated_at']}",
        f"- Model: {payload['model']}",
        f"- Base URL: {payload['base_url']}",
        f"- Case Count: {payload['case_count']}",
        f"- OK: {status_counts.get('ok', 0)}",
        f"- Empty: {status_counts.get('empty', 0)}",
        f"- Error: {status_counts.get('error', 0)}",
        f"- Avg TTFT: {_format_seconds(summary.get('avg_ttft'))}",
        f"- P50 TTFT: {_format_seconds(summary.get('p50_ttft'))}",
        f"- P90 TTFT: {_format_seconds(summary.get('p90_ttft'))}",
        f"- Avg Total Time: {_format_seconds(summary.get('avg_total_time'))}",
        f"- P50 Total Time: {_format_seconds(summary.get('p50_total_time'))}",
        f"- P90 Total Time: {_format_seconds(summary.get('p90_total_time'))}",
        "",
        "## Short Chain Tasks",
        "",
    ]

    short_results = [item for item in results if item.get("chain_type") != "long"]
    short_scenes = sorted({str(item.get("scene", "")) for item in short_results})
    for scene in short_scenes:
        scene_items = [item for item in short_results if item.get("scene") == scene]
        lines.extend([f"### {scene}", ""])
        for item in scene_items:
            lines.extend(_render_case_block(item))

    lines.extend(["## Long Chain Tasks", ""])
    for item in results:
        if item.get("chain_type") == "long":
            lines.extend(_render_case_block(item))

    return "\n".join(lines).rstrip() + "\n"


def _render_case_block(item: dict[str, Any]) -> list[str]:
    title = str(item.get("title", "")).strip()
    label = f"Case {item['case_id']}"
    if title:
        label = f"{label} - {title}"

    focus = ", ".join(str(value) for value in item.get("planning_focus", [])) or "-"
    raw_output = str(item.get("planner_raw_output", ""))
    if not raw_output:
        raw_output = f"[{item.get('status', 'unknown')}] {item.get('error_message', '')}".strip()

    return [
        f"#### {label}",
        "",
        f"- Task: {item['task']}",
        f"- Expected Complexity: {item['expected_complexity'] or '-'}",
        f"- Planning Focus: {focus}",
        f"- Status: {item['status']}",
        f"- TTFT: {_format_seconds(item.get('time_to_first_token'))}",
        f"- Total Time: {_format_seconds(item.get('total_time'))}",
        "",
        "```text",
        raw_output,
        "```",
        "",
    ]


def _format_seconds(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    return f"{float(value):.3f}s"


def write_outputs(payload: dict[str, Any], output_prefix: str | Path) -> tuple[Path, Path]:
    """Write JSON and markdown outputs to disk."""

    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")

    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(
        render_markdown_report(payload),
        encoding="utf-8",
    )

    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    """Run planner-only batch generation over the TaskSpec testset."""

    args = parse_args(argv)
    load_local_env(PROJECT_ROOT)
    testset = load_testset(args.input)
    cases = collect_cases(testset)
    model_config = build_model_config()
    planner_client = PlannerClient(model_config)
    results = run_cases(cases, planner_client)
    payload = build_json_payload(
        input_path=args.input,
        model_config=model_config,
        results=results,
    )
    json_path, md_path = write_outputs(payload, args.output_prefix)

    status_counts = Counter(str(item.get("status", "unknown")) for item in results)
    print(f"Wrote JSON report: {json_path}")
    print(f"Wrote Markdown report: {md_path}")
    print(
        f"Cases: {len(results)} | OK: {status_counts.get('ok', 0)} | "
        f"Empty: {status_counts.get('empty', 0)} | Error: {status_counts.get('error', 0)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
