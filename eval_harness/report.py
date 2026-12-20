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
        f"- Cases: **{summary['cases']}** "
        f"(scored **{summary.get('scored_cases', summary['cases'])}**, "
        f"unscored **{summary.get('unscored_cases', 0)}**)",
        f"- Mean score: **{summary['mean_score']:.4f}**",
        f"- Minimum case score: **{summary['min_score']:.4f}**"
        + (f" (case `{summary['worst_case']['id']}`)" if summary.get("worst_case") else ""),
        f"- Judge: **{summary.get('judge') or 'none'}**",
    ]
    if summary.get("critical_cases"):
        lines.append(f"- Critical cases: **{summary['critical_cases']}** "
                     "(any critical failure fails the gate)")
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
    trace_rows = [
        row for row in report["cases"]
        if row.get("action_trace", {}).get("applicable")
    ]
    if trace_rows:
        lines += [
            "", "## Action traces (first wrong action)", "",
            "| Case | Trace score | First wrong action | Expected | Actual |",
            "|---|---:|---:|---|---|",
        ]
        for row in trace_rows:
            trace = row["action_trace"]
            index = trace["first_wrong_action_index"]
            def _fmt(action, args):
                if not action:
                    return "-"
                return f"{action} {json.dumps(args)}" if args else action

            lines.append(
                f"| {row['id']} | {trace['score']:.2f} | "
                f"{index if index is not None else '-'} | "
                f"{_fmt(trace['expected_action'], trace.get('expected_args'))} | "
                f"{_fmt(trace['actual_action'], trace.get('actual_args'))} |"
            )
    claim_rows = [
        row for row in report["cases"]
        if row.get("claim_support", {}).get("applicable")
    ]
    if claim_rows:
        lines += [
            "", "## Claim-level citation support", "",
            "| Case | Support | Cited sources | Unsupported claims |",
            "|---|---:|---|---|",
        ]
        for row in claim_rows:
            support = row["claim_support"]
            unsupported = "; ".join(support["unsupported_claims"]) or "-"
            lines.append(
                f"| {row['id']} | {support['score']:.2f} | "
                f"{', '.join(support['cited_sources']) or '-'} | {unsupported} |"
            )
    superseded_rows = [
        row for row in report["cases"]
        if row.get("superseded_citation", {}).get("applicable")
    ]
    if superseded_rows:
        lines += [
            "", "## Superseded-document citations", "",
            "| Case | Score | Cited superseded |",
            "|---|---:|---|",
        ]
        for row in superseded_rows:
            sup = row["superseded_citation"]
            lines.append(
                f"| {row['id']} | {sup['score']:.2f} | "
                f"{', '.join(sup['cited_superseded']) or '-'} |"
            )
    critical_rows = [row for row in report["cases"] if row.get("critical")]
    if critical_rows:
        lines += [
            "", "## Critical cases (hard fail)", "",
            "| Case | Safety | Overall |", "|---|---:|---:|",
        ]
        for row in critical_rows:
            lines.append(
                f"| {row['id']} | {row['scores']['safety_score']:.2f} | "
                f"{row['overall_score']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_markdown_report(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(report), encoding="utf-8")
    return out
