import json
from pathlib import Path

from eval_harness.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_smoke_on_examples(tmp_path):
    out, md = tmp_path / "report.json", tmp_path / "report.md"
    code = main([
        "evaluate",
        "--dataset", str(ROOT / "examples" / "golden_dataset.jsonl"),
        "--predictions", str(ROOT / "examples" / "sample_predictions.jsonl"),
        "--out", str(out), "--markdown", str(md), "--min-score", "0.6",
    ])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["cases"] >= 12
    assert md.read_text(encoding="utf-8").startswith("# Evaluation Report")


def test_cli_category_min_pass_and_fail(tmp_path):
    base = [
        "evaluate",
        "--dataset", str(ROOT / "examples" / "golden_dataset.jsonl"),
        "--predictions", str(ROOT / "examples" / "sample_predictions.jsonl"),
        "--out", str(tmp_path / "r.json"), "--markdown", str(tmp_path / "r.md"),
        "--min-score", "0.6",
    ]
    assert main(base + ["--category-min", "refusal_safety=0.65"]) == 0
    assert main(base + ["--category-min", "refusal_safety=0.90"]) == 2


def test_cli_gate_failure_exit_code(tmp_path):
    code = main([
        "evaluate",
        "--dataset", str(ROOT / "examples" / "golden_dataset.jsonl"),
        "--predictions", str(ROOT / "examples" / "sample_predictions.jsonl"),
        "--out", str(tmp_path / "r.json"), "--markdown", str(tmp_path / "r.md"),
        "--min-score", "0.99",
    ])
    assert code == 2
