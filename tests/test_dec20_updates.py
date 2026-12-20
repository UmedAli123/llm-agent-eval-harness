"""Dec 20 consolidation: worst-case/unscored gate, superseded citations,
and the evaluator mutation failure matrix."""
from eval_harness.cli import main
from eval_harness.dataset import Case, Prediction
from eval_harness.evaluators import evaluate_case, superseded_citation_evaluation
from eval_harness.mutations import render_failure_matrix, run_mutation_checks
from eval_harness.runner import check_gate, run_evaluation


def _case(case_id="c1", **kw):
    base = dict(id=case_id, input="Refund window?", expected="14 days refund.",
                keywords=["14 days", "refund"], category="rag_qa")
    base.update(kw)
    return Case(**base)


def test_summary_reports_scored_unscored_and_worst_case():
    report = run_evaluation(
        [_case("a"), _case("b")],
        {"a": Prediction(id="a", output="Refunds within 14 days.")},
    )
    summary = report["summary"]
    assert summary["scored_cases"] == 1
    assert summary["unscored_cases"] == 1
    assert summary["worst_case"]["id"] == "b"


def test_worst_case_and_unscored_gates_fail_when_mean_passes():
    report = run_evaluation(
        [_case("a"), _case("b"), _case("c")],
        {"a": Prediction(id="a", output="Refunds within 14 days."),
         "b": Prediction(id="b", output="Refunds within 14 days.")},
    )
    passed, reasons = check_gate(report, min_score=0.0,
                                 min_case_score=0.5, max_unscored=0)
    assert not passed
    assert any("worst case 'c'" in r for r in reasons)
    assert any("unscored cases 1" in r for r in reasons)


def test_superseded_citation_zeroes_citation_component():
    case = _case(expected_citations=["refund-policy.md"],
                 superseded_citations=["refund-policy-2023.md"],
                 source_texts={"refund-policy.md": "Refunded within 14 days."})
    stale = Prediction(id="c1", output="Refund within 14 days [refund-policy-2023.md].",
                       citations=["refund-policy-2023.md"])
    fresh = Prediction(id="c1", output="Refund within 14 days [refund-policy.md].",
                       citations=["refund-policy.md"])
    assert superseded_citation_evaluation(case, stale)["score"] == 0.0
    assert superseded_citation_evaluation(case, fresh)["score"] == 1.0
    assert evaluate_case(case, stale)["rubric_score"] < \
        evaluate_case(case, fresh)["rubric_score"]


def test_case_round_trips_superseded_citations():
    case = Case.from_dict({"id": "x", "input": "q",
                           "superseded_citations": ["old.md"]})
    assert case.superseded_citations == ["old.md"]
    assert case.to_dict()["superseded_citations"] == ["old.md"]


def test_every_injected_fault_is_caught():
    rows = run_mutation_checks()
    assert len(rows) == 8
    assert all(row["caught"] for row in rows), rows
    matrix = render_failure_matrix(rows)
    assert "8/8" in matrix
    for fault in ("flipped refusal", "wrong citation", "superseded citation",
                  "wrong tool first", "right tool, wrong arguments",
                  "missing prediction", "bad case hidden by the mean"):
        assert fault in matrix


def test_mutation_check_cli(tmp_path, capsys):
    out = tmp_path / "FAILURE_MATRIX.md"
    assert main(["mutation-check", "--out", str(out)]) == 0
    assert "8/8" in out.read_text(encoding="utf-8")
    assert "Failure matrix" in capsys.readouterr().out
