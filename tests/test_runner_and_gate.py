import json

import pytest

from eval_harness.dataset import Case, Prediction, load_dataset, load_predictions
from eval_harness.judge import MockJudge, OpenAICompatibleJudge
from eval_harness.report import render_markdown, write_json_report
from eval_harness.runner import check_gate, run_evaluation


def sample_cases():
    return [
        Case(id="a", input="q1", expected="refund within 14 days",
             keywords=["refund"], category="rag_qa"),
        Case(id="b", input="q2", expected="warranty 24 month",
             keywords=["warranty"], category="rag_qa"),
    ]


def test_dataset_loading_and_duplicates(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": "a", "input": "q", "expected": "e"}\n', encoding="utf-8")
    assert load_dataset(path)[0].id == "a"
    path.write_text('{"id": "a", "input": "q"}\n{"id": "a", "input": "q2"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_dataset(path)


def test_predictions_loading(tmp_path):
    path = tmp_path / "pred.jsonl"
    path.write_text('{"id": "a", "output": "hello", "latency_ms": 10}\n', encoding="utf-8")
    preds = load_predictions(path)
    assert preds["a"].output == "hello"
    assert preds["a"].latency_ms == 10


def test_runner_aggregate_and_missing_prediction():
    report = run_evaluation(
        sample_cases(),
        {"a": Prediction("a", "refund within 14 days", latency_ms=100, cost_usd=0.01)},
        judge=MockJudge(),
    )
    assert report["summary"]["cases"] == 2
    assert report["summary"]["by_category"]["rag_qa"] == report["summary"]["mean_score"]
    missing = [c for c in report["cases"] if c["id"] == "b"][0]
    assert missing["missing_prediction"] is True
    assert report["summary"]["mean_latency_ms"] == 100


def test_gate_pass_fail_and_baseline(tmp_path):
    report = run_evaluation(sample_cases(), {
        "a": Prediction("a", "refund within 14 days"),
        "b": Prediction("b", "warranty 24 month"),
    })
    passed, _ = check_gate(report, min_score=0.5)
    assert passed
    passed, reasons = check_gate(report, min_score=1.01)
    assert not passed and reasons
    baseline = tmp_path / "baseline.json"
    write_json_report({"summary": {"mean_score": 1.0}, "cases": []}, baseline)
    weaker = run_evaluation(sample_cases(), {"a": Prediction("a", "unrelated answer")})
    passed, reasons = check_gate(weaker, min_score=0.0, baseline_path=baseline, max_drop=0.01)
    assert not passed and "baseline" in reasons[0]


def test_category_floor_catches_failure_hidden_by_overall_mean():
    report = {
        "summary": {
            "mean_score": 0.8124,
            "by_category": {"rag_qa": 0.95, "refusal_safety": 0.40},
        },
        "cases": [],
    }
    passed, _ = check_gate(report, min_score=0.6)
    assert passed
    passed, reasons = check_gate(
        report,
        min_score=0.6,
        category_min_scores={"refusal_safety": 0.65},
    )
    assert not passed
    assert "refusal_safety" in reasons[0] and "below minimum" in reasons[0]


def test_category_floor_missing_category_and_invalid_floor():
    report = {"summary": {"mean_score": 0.9, "by_category": {}}, "cases": []}
    passed, reasons = check_gate(
        report, category_min_scores={"refusal_safety": 0.65}
    )
    assert not passed and "missing from the report" in reasons[0]
    with pytest.raises(ValueError, match="between 0 and 1"):
        check_gate(report, category_min_scores={"refusal_safety": 1.1})


def test_baseline_category_drop_cannot_hide_behind_overall_mean(tmp_path):
    baseline = tmp_path / "baseline.json"
    write_json_report(
        {
            "summary": {
                "mean_score": 0.81,
                "by_category": {"rag_qa": 0.83, "refusal_safety": 0.69},
            },
            "cases": [],
        },
        baseline,
    )
    report = {
        "summary": {
            "mean_score": 0.82,
            "by_category": {"rag_qa": 0.95, "refusal_safety": 0.55},
        },
        "cases": [],
    }
    passed, reasons = check_gate(
        report, min_score=0.6, baseline_path=baseline, max_drop=0.05
    )
    assert not passed
    assert any("refusal_safety" in reason for reason in reasons)


def test_mock_judge_deterministic_and_openai_requires_env(monkeypatch):
    case, pred = sample_cases()[0], Prediction("a", "refund within 14 days")
    assert MockJudge().judge(case, pred).score == MockJudge().judge(case, pred).score
    for var in ("EVAL_JUDGE_BASE_URL", "EVAL_JUDGE_API_KEY", "EVAL_JUDGE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValueError, match="Missing judge configuration"):
        OpenAICompatibleJudge()


def test_report_writers(tmp_path):
    report = run_evaluation(sample_cases(), {"a": Prediction("a", "refund")})
    out = write_json_report(report, tmp_path / "r.json")
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["cases"] == 2
    md = render_markdown(report)
    assert "# Evaluation Report" in md and "| a |" in md
