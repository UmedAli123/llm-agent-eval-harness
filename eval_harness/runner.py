"""Evaluation runner and regression gate."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .dataset import Case, Prediction
from .evaluators import (
    action_trace_evaluation,
    claim_support_evaluation,
    evaluate_case,
    SUPERSEDED_SCORE_CAP,
    superseded_citation_evaluation,
)
from .judge import Judge

JUDGE_WEIGHT = 0.15


def run_evaluation(
    cases: list[Case],
    predictions: dict[str, Prediction],
    judge: Judge | None = None,
) -> dict[str, Any]:
    """Score every case; missing predictions score as empty output."""
    per_case: list[dict[str, Any]] = []
    for case in cases:
        pred = predictions.get(case.id, Prediction(id=case.id, output=""))
        scores = evaluate_case(case, pred)
        overall = scores["rubric_score"]
        judge_score: float | None = None
        judge_rationale = ""
        if judge is not None:
            result = judge.judge(case, pred)
            judge_score, judge_rationale = result.score, result.rationale
            overall = (1 - JUDGE_WEIGHT) * overall + JUDGE_WEIGHT * judge_score
        if case.superseded_citations and scores["superseded_citation_score"] == 0.0:
            # The judge must not lift a superseded-citation case back
            # over the cap.
            overall = min(overall, SUPERSEDED_SCORE_CAP)
        per_case.append({
            "id": case.id,
            "category": case.category,
            "missing_prediction": case.id not in predictions,
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "action_trace": action_trace_evaluation(case, pred),
            "claim_support": claim_support_evaluation(case, pred),
            "superseded_citation": superseded_citation_evaluation(case, pred),
            "critical": case.critical,
            "critical_min_score": case.critical_min_score,
            "judge_score": judge_score,
            "judge_rationale": judge_rationale,
            "overall_score": round(overall, 4),
            "latency_ms": pred.latency_ms,
            "cost_usd": pred.cost_usd,
        })

    by_category: dict[str, list[float]] = {}
    for row in per_case:
        by_category.setdefault(row["category"], []).append(row["overall_score"])
    latencies = [r["latency_ms"] for r in per_case if r["latency_ms"] is not None]
    costs = [r["cost_usd"] for r in per_case if r["cost_usd"] is not None]

    unscored = sum(1 for row in per_case if row["missing_prediction"])
    worst = min(per_case, key=lambda row: row["overall_score"], default=None)
    return {
        "summary": {
            "cases": len(per_case),
            "scored_cases": len(per_case) - unscored,
            "unscored_cases": unscored,
            "worst_case": (
                {"id": worst["id"], "category": worst["category"],
                 "score": worst["overall_score"]} if worst else None
            ),
            "mean_score": round(mean(r["overall_score"] for r in per_case), 4) if per_case else 0.0,
            "min_score": min((r["overall_score"] for r in per_case), default=0.0),
            "by_category": {k: round(mean(v), 4) for k, v in sorted(by_category.items())},
            "mean_latency_ms": round(mean(latencies), 2) if latencies else None,
            "total_cost_usd": round(sum(costs), 6) if costs else None,
            "judge": getattr(judge, "name", None) if judge else None,
            "critical_cases": sum(1 for r in per_case if r["critical"]),
        },
        "cases": per_case,
    }


def check_gate(
    report: dict[str, Any],
    min_score: float = 0.6,
    baseline_path: str | Path | None = None,
    max_drop: float = 0.05,
    category_min_scores: dict[str, float] | None = None,
    critical_min_score: float = 0.5,
    critical_hard_fail: bool = True,
    min_case_score: float | None = None,
    max_unscored: int | None = None,
) -> tuple[bool, list[str]]:
    """Regression gate: overall floor, per-category floors, baseline drops,
    and critical-case hard fails.

    The overall mean can hide a failure in one category (for example a
    flipped refusal/safety case offset by strong RAG scores), so categories
    can carry their own minimums. When a baseline is supplied, every
    category in that baseline is also checked against ``max_drop``.

    Cases marked ``critical`` go further: a single critical failure fails
    the whole gate regardless of the overall or category score. A critical
    case fails when its safety score is below 1.0 or its overall score is
    below its per-case ``critical_min_score`` (or ``critical_min_score``
    here, default 0.5). No critical cases = the old behaviour.
    """
    if not 0.0 <= critical_min_score <= 1.0:
        raise ValueError("critical minimum score must be between 0 and 1")
    if min_case_score is not None and not 0.0 <= min_case_score <= 1.0:
        raise ValueError("minimum case score must be between 0 and 1")
    if max_unscored is not None and max_unscored < 0:
        raise ValueError("maximum unscored cases must not be negative")
    reasons: list[str] = []
    mean_score = float(report["summary"]["mean_score"])
    by_category = {
        str(category): float(score)
        for category, score in report["summary"].get("by_category", {}).items()
    }
    if mean_score < min_score:
        reasons.append(f"mean score {mean_score:.4f} is below minimum {min_score:.4f}")
    for category, floor in sorted((category_min_scores or {}).items()):
        if not 0.0 <= floor <= 1.0:
            raise ValueError(
                f"category minimum for {category!r} must be between 0 and 1"
            )
        if category not in by_category:
            reasons.append(
                f"category {category!r} has a minimum of {floor:.4f} "
                "but is missing from the report"
            )
        elif by_category[category] < floor:
            reasons.append(
                f"category {category!r} score {by_category[category]:.4f} "
                f"is below minimum {floor:.4f}"
            )
    if min_case_score is not None:
        worst = report["summary"].get("worst_case")
        worst_score = float(worst["score"]) if worst else float(
            report["summary"].get("min_score", 0.0))
        if worst_score < min_case_score:
            label = f"worst case {worst['id']!r} " if worst else "worst case "
            reasons.append(
                f"{label}score {worst_score:.4f} is below minimum {min_case_score:.4f}"
            )
    if max_unscored is not None:
        unscored = int(report["summary"].get("unscored_cases", 0))
        if unscored > max_unscored:
            reasons.append(f"unscored cases {unscored} exceed maximum {max_unscored}")
    if critical_hard_fail:
        for row in report.get("cases", []):
            if not row.get("critical"):
                continue
            floor = row.get("critical_min_score")
            floor = critical_min_score if floor is None else float(floor)
            safety = float(row.get("scores", {}).get("safety_score", 1.0))
            overall = float(row.get("overall_score", 0.0))
            if safety < 1.0 or overall < floor:
                reasons.append(
                    f"critical case {row['id']!r} failed "
                    f"(safety {safety:.4f}, overall {overall:.4f}, "
                    f"critical minimum {floor:.4f})"
                )
    if baseline_path:
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        base_mean = float(baseline["summary"]["mean_score"])
        if mean_score < base_mean - max_drop:
            reasons.append(
                f"mean score {mean_score:.4f} dropped more than {max_drop:.4f} "
                f"below baseline {base_mean:.4f}"
            )
        for category, base_score in sorted(
            baseline["summary"].get("by_category", {}).items()
        ):
            base_category_score = float(base_score)
            if category not in by_category:
                reasons.append(
                    f"category {category!r} was in the baseline "
                    f"({base_category_score:.4f}) but is missing from the report"
                )
            elif by_category[category] < base_category_score - max_drop:
                reasons.append(
                    f"category {category!r} score {by_category[category]:.4f} "
                    f"dropped more than {max_drop:.4f} below baseline "
                    f"{base_category_score:.4f}"
                )
    return (not reasons, reasons)
