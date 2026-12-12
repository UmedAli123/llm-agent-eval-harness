"""Command line interface.

Example:
    python -m eval_harness.cli evaluate \
        --dataset examples/golden_dataset.jsonl \
        --predictions examples/sample_predictions.jsonl \
        --out reports/report.json --markdown reports/report.md \
        --min-score 0.6

Exit codes: 0 = gate passed, 2 = gate failed, 1 = error.
"""
from __future__ import annotations

import argparse
import sys

from .dataset import load_dataset, load_predictions
from .judge import make_judge
from .report import write_json_report, write_markdown_report
from .runner import check_gate, run_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval-harness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("evaluate", help="Evaluate predictions against a golden dataset")
    ev.add_argument("--dataset", required=True, help="Golden dataset JSONL")
    ev.add_argument("--predictions", default="examples/sample_predictions.jsonl",
                    help="Predictions JSONL (default: %(default)s)")
    ev.add_argument("--out", default="reports/report.json", help="JSON report path")
    ev.add_argument("--markdown", default="reports/report.md", help="Markdown report path")
    ev.add_argument("--min-score", type=float, default=0.6,
                    help="Regression gate: minimum mean score")
    ev.add_argument("--baseline", default=None,
                    help="Baseline JSON report to compare against")
    ev.add_argument("--max-drop", type=float, default=0.05,
                    help="Maximum allowed mean-score drop vs baseline")
    ev.add_argument("--judge", choices=["mock", "openai", "none"], default="mock",
                    help="LLM-as-judge backend (default: mock, offline)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "evaluate":
        return 1
    try:
        cases = load_dataset(args.dataset)
        predictions = load_predictions(args.predictions)
        report = run_evaluation(cases, predictions, judge=make_judge(args.judge))
        write_json_report(report, args.out)
        write_markdown_report(report, args.markdown)
        passed, reasons = check_gate(report, args.min_score, args.baseline, args.max_drop)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    print(f"Cases: {summary['cases']}  Mean score: {summary['mean_score']:.4f}  "
          f"Min case: {summary['min_score']:.4f}  Judge: {summary['judge']}")
    for category, score in summary["by_category"].items():
        print(f"  {category}: {score:.4f}")
    print(f"Reports: {args.out}, {args.markdown}")
    if passed:
        print(f"Gate: PASS (min-score {args.min_score})")
        return 0
    print("Gate: FAIL", file=sys.stderr)
    for reason in reasons:
        print(f"  - {reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
