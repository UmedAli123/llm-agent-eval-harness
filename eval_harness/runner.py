"""Evaluation runner and regression gate."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .dataset import Case, Prediction
from .evaluators import evaluate_case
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
        per_case.append({
            "id": case.id,
            "category": case.category,
            "missing_prediction": case.id not in predictions,
            "scores": {k: round(v, 4) for k, v in scores.items()},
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

    return {
        "summary": {
            "cases": len(per_case),
            "mean_score": round(mean(r["overall_score"] for r in per_case), 4) if per_case else 0.0,
            "min_score": min((r["overall_score"] for r in per_case), default=0.0),
            "by_category": {k: round(mean(v), 4) for k, v in sorted(by_category.items())},
            "mean_latency_ms": round(mean(latencies), 2) if latencies else None,
            "total_cost_usd": round(sum(costs), 6) if costs else None,
            "judge": getattr(judge, "name", None) if judge else None,
        },
        "cases": per_case,
    }


def check_gate(
    report: dict[str, Any],
    min_score: float = 0.6,
    baseline_path: str | Path | None = None,
    max_drop: float = 0.05,
) -> tuple[bool, list[str]]:
    """Regression gate: absolute floor plus optional drop vs a baseline report."""
    reasons: list[str] = []
    mean_score = float(report["summary"]["mean_score"])
    if mean_score < min_score:
        reasons.append(f"mean score {mean_score:.4f} is below minimum {min_score:.4f}")
    if baseline_path:
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        base_mean = float(baseline["summary"]["mean_score"])
        if mean_score < base_mean - max_drop:
            reasons.append(
                f"mean score {mean_score:.4f} dropped more than {max_drop:.4f} "
                f"below baseline {base_mean:.4f}"
            )
    return (not reasons, reasons)
