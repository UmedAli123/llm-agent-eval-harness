"""JSON and Markdown report writers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json_report(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Evaluation Report",
        "",
        f"- Cases: **{summary['cases']}**",
        f"- Mean score: **{summary['mean_score']:.4f}**",
        f"- Minimum case score: **{summary['min_score']:.4f}**",
        f"- Judge: **{summary.get('judge') or 'none'}**",
    ]
    if summary.get("mean_latency_ms") is not None:
        lines.append(f"- Mean latency: **{summary['mean_latency_ms']} ms**")
    if summary.get("total_cost_usd") is not None:
        lines.append(f"- Total cost: **${summary['total_cost_usd']}**")
    lines += ["", "## By category", "", "| Category | Mean score |", "|---|---:|"]
    for category, score in summary["by_category"].items():
        lines.append(f"| {category} | {score:.4f} |")
    lines += [
        "", "## Per case", "",
        "| Case | Category | Keyword | Similarity | Citation | Safety | Judge | Overall |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["cases"]:
        s = row["scores"]
        judge = f"{row['judge_score']:.4f}" if row["judge_score"] is not None else "-"
        lines.append(
            f"| {row['id']} | {row['category']} | {s['keyword_coverage']:.2f} | "
            f"{s['semantic_similarity']:.2f} | {s['citation_score']:.2f} | "
            f"{s['safety_score']:.2f} | {judge} | **{row['overall_score']:.4f}** |"
        )
    lines.append("")
    return "\n".join(lines)


def write_markdown_report(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(report), encoding="utf-8")
    return out
