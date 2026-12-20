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
from .failures import ingest_failures
from .judge import GROQ_DEFAULT_MODEL, make_judge
from .report import write_json_report, write_markdown_report
from .mutations import render_failure_matrix, run_mutation_checks
from .runner import check_gate, run_evaluation


def _category_min(value: str) -> tuple[str, float]:
    category, separator, score = value.partition("=")
    category = category.strip()
    if not separator or not category:
        raise argparse.ArgumentTypeError(
            "expected CATEGORY=SCORE, for example refusal_safety=0.65"
        )
    try:
        floor = float(score)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"category minimum score must be a number: {value!r}"
        ) from exc
    if not 0.0 <= floor <= 1.0:
        raise argparse.ArgumentTypeError(
            "category minimum score must be between 0 and 1"
        )
    return category, floor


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
    ev.add_argument("--min-case-score", type=float, default=None,
                    help="Regression gate: minimum score for the worst single case")
    ev.add_argument("--max-unscored", type=int, default=None,
                    help="Regression gate: maximum cases with no prediction")
    ev.add_argument("--baseline", default=None,
                    help="Baseline JSON report to compare against")
    ev.add_argument("--max-drop", type=float, default=0.05,
                    help="Maximum allowed overall or per-category score drop vs baseline")
    ev.add_argument("--category-min", action="append", type=_category_min,
                    default=[], metavar="CATEGORY=SCORE",
                    help="Per-category minimum score; repeat for each category, "
                         "for example --category-min refusal_safety=0.65")
    ev.add_argument("--judge", choices=["mock", "groq", "openai", "none"],
                    default="mock",
                    help="LLM-as-judge backend (default: mock, offline; "
                         "groq reads GROQ_API_KEY from the environment)")
    ev.add_argument("--model", default=GROQ_DEFAULT_MODEL,
                    help="Judge model for --judge groq "
                         "(default: %(default)s)")
    ev.add_argument("--critical-min-score", type=float, default=0.5,
                    help="Critical cases below this overall score (or with "
                         "safety below 1.0) hard-fail the gate (default: 0.5)")
    ev.add_argument("--disable-critical-hard-fail", action="store_true",
                    help="Do not hard-fail the gate on critical cases")
    ing = sub.add_parser(
        "ingest-failures",
        help="Convert production failure records into a new versioned "
             "golden dataset (sanitised, deduplicated, with manifest)",
    )
    ing.add_argument("--failures", required=True, help="Production failures JSONL")
    ing.add_argument("--dataset", required=True, help="Existing golden dataset JSONL")
    ing.add_argument("--out", required=True, help="New versioned dataset JSONL")
    ing.add_argument("--manifest", required=True, help="Manifest/changelog JSON path")
    ing.add_argument("--version", required=True, help="Dataset version label, e.g. v2")
    ing.add_argument("--source", default="production",
                     help="Where the failures came from (default: production)")
    ing.add_argument("--date", default=None, help="Manifest date (YYYY-MM-DD)")
    mut = sub.add_parser(
        "mutation-check",
        help="Inject known faults and verify which check catches each one",
    )
    mut.add_argument("--out", default=None,
                     help="Write the failure matrix Markdown to this path")
    ing.add_argument("--similarity-threshold", type=float, default=0.9,
                     help="Near-duplicate input similarity (default: 0.9)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "ingest-failures":
        try:
            manifest = ingest_failures(
                args.failures, args.dataset, args.out, args.manifest,
                version=args.version, source=args.source, on_date=args.date,
                similarity_threshold=args.similarity_threshold,
            )
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            f"Dataset {manifest['version']}: {manifest['total_cases']} cases "
            f"({manifest['added_count']} added, {manifest['deduped_count']} "
            f"deduped, {manifest['skipped_count']} skipped, "
            f"{manifest['redactions']} redactions)"
        )
        print(f"Wrote: {args.out}, {args.manifest}")
        return 0
    if args.command == "mutation-check":
        rows = run_mutation_checks()
        matrix = render_failure_matrix(rows)
        if args.out:
            from pathlib import Path
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(matrix, encoding="utf-8")
            print(f"Wrote: {args.out}")
        print(matrix)
        return 0 if all(row["caught"] for row in rows) else 2
    if args.command != "evaluate":
        return 1
    try:
        cases = load_dataset(args.dataset)
        predictions = load_predictions(args.predictions)
        # --model is the Groq judge model; the generic OpenAI-compatible
        # judge keeps taking its model from EVAL_JUDGE_MODEL unless the
        # user explicitly overrode --model.
        judge_model = args.model if (
            args.judge == "groq" or args.model != GROQ_DEFAULT_MODEL
        ) else None
        report = run_evaluation(
            cases, predictions, judge=make_judge(args.judge, model=judge_model)
        )
        write_json_report(report, args.out)
        write_markdown_report(report, args.markdown)
        category_min_scores: dict[str, float] = {}
        for category, floor in args.category_min:
            if category in category_min_scores:
                raise ValueError(f"duplicate --category-min for {category!r}")
            category_min_scores[category] = floor
        passed, reasons = check_gate(
            report,
            args.min_score,
            args.baseline,
            args.max_drop,
            category_min_scores=category_min_scores,
            critical_min_score=args.critical_min_score,
            critical_hard_fail=not args.disable_critical_hard_fail,
            min_case_score=args.min_case_score,
            max_unscored=args.max_unscored,
        )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    worst = summary.get("worst_case") or {}
    print(f"Cases: {summary['cases']} (scored {summary.get('scored_cases', summary['cases'])}, "
          f"unscored {summary.get('unscored_cases', 0)})  "
          f"Mean score: {summary['mean_score']:.4f}  "
          f"Worst case: {worst.get('id', '-')} {summary['min_score']:.4f}  "
          f"Judge: {summary['judge']}")
    for category, score in summary["by_category"].items():
        print(f"  {category}: {score:.4f}")
    print(f"Reports: {args.out}, {args.markdown}")
    if passed:
        category_note = ""
        if args.category_min:
            category_note = ", category mins " + ", ".join(
                f"{category}={floor:g}" for category, floor in args.category_min
            )
        print(f"Gate: PASS (min-score {args.min_score}{category_note})")
        return 0
    print("Gate: FAIL", file=sys.stderr)
    for reason in reasons:
        print(f"  - {reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
