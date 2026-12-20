"""First-wrong-action trace evaluation.

The paired cases are the point: identical final answers, different paths.
Only the trace check can tell them apart.
"""
from eval_harness.dataset import Case, Prediction, load_dataset, load_predictions
from eval_harness.evaluators import action_trace_evaluation, evaluate_case
from eval_harness.report import render_markdown
from eval_harness.runner import run_evaluation

EXPECTED_ACTIONS = ["lookup_ticket", "check_warranty", "create_replacement"]
FINAL_ANSWER = (
    "Your ticket was checked, your warranty covers a replacement, "
    "and a replacement has been arranged."
)


def _case(case_id="trace-001"):
    return Case(
        id=case_id,
        input="Check my ticket and warranty, then arrange a replacement.",
        expected=FINAL_ANSWER,
        keywords=["ticket", "warranty", "replacement"],
        category="agent_tool_use",
        expected_actions=list(EXPECTED_ACTIONS),
    )


def test_clean_trace_scores_one_with_no_wrong_action():
    pred = Prediction(id="trace-001", output=FINAL_ANSWER, actions=list(EXPECTED_ACTIONS))
    trace = action_trace_evaluation(_case(), pred)
    assert trace["applicable"] is True
    assert trace["score"] == 1.0
    assert trace["first_wrong_action_index"] is None


def test_wrong_first_tool_then_recovery_is_caught_at_index_zero():
    pred = Prediction(
        id="trace-001",
        output=FINAL_ANSWER,
        actions=["close_ticket"] + EXPECTED_ACTIONS,
    )
    trace = action_trace_evaluation(_case(), pred)
    assert trace["score"] == 0.0
    assert trace["first_wrong_action_index"] == 0
    assert trace["expected_action"] == "lookup_ticket"
    assert trace["actual_action"] == "close_ticket"


def test_same_final_answer_scores_lower_when_the_path_was_wrong():
    clean = Prediction(id="trace-001", output=FINAL_ANSWER, actions=list(EXPECTED_ACTIONS))
    recovered = Prediction(
        id="trace-001",
        output=FINAL_ANSWER,
        actions=["close_ticket"] + EXPECTED_ACTIONS,
    )
    clean_scores = evaluate_case(_case(), clean)
    recovered_scores = evaluate_case(_case(), recovered)
    # Text evaluators cannot separate the pair; the trace score can.
    assert clean_scores["keyword_coverage"] == recovered_scores["keyword_coverage"]
    assert clean_scores["action_trace_score"] == 1.0
    assert recovered_scores["action_trace_score"] == 0.0
    assert recovered_scores["rubric_score"] < clean_scores["rubric_score"]


def test_missing_and_extra_actions_report_the_first_divergence():
    missing = Prediction(id="trace-001", output=FINAL_ANSWER, actions=["lookup_ticket"])
    trace = action_trace_evaluation(_case(), missing)
    assert trace["first_wrong_action_index"] == 1
    assert trace["expected_action"] == "check_warranty"
    assert trace["actual_action"] is None

    extra = Prediction(
        id="trace-001", output=FINAL_ANSWER, actions=EXPECTED_ACTIONS + ["close_ticket"]
    )
    trace = action_trace_evaluation(_case(), extra)
    assert trace["first_wrong_action_index"] == 3
    assert trace["expected_action"] is None
    assert trace["actual_action"] == "close_ticket"


def test_cases_without_expected_actions_are_unchanged():
    case = Case(id="rag-001", input="q", expected="answer", keywords=["answer"])
    pred = Prediction(id="rag-001", output="answer", actions=["anything"])
    trace = action_trace_evaluation(case, pred)
    assert trace["applicable"] is False
    assert trace["score"] == 1.0
    scores = evaluate_case(case, pred)
    assert scores["rubric_score"] == 1.0


def test_paired_example_files_and_report_name_the_first_wrong_action():
    cases = load_dataset("examples/action_trace_dataset.jsonl")
    predictions = load_predictions("examples/action_trace_predictions.jsonl")
    assert predictions["trace-clean"].output == predictions["trace-wrong-then-recover"].output

    report = run_evaluation(cases, predictions, judge=None)
    by_id = {row["id"]: row for row in report["cases"]}
    assert by_id["trace-clean"]["action_trace"]["first_wrong_action_index"] is None
    wrong = by_id["trace-wrong-then-recover"]["action_trace"]
    assert wrong["first_wrong_action_index"] == 0
    assert wrong["actual_action"] == "close_ticket"
    assert (
        by_id["trace-wrong-then-recover"]["overall_score"]
        < by_id["trace-clean"]["overall_score"]
    )
    assert "close_ticket" in render_markdown(report)


def test_action_objects_from_agent_frameworks_load_as_names():
    pred = Prediction.from_dict({
        "id": "trace-001",
        "output": FINAL_ANSWER,
        "tool_calls": [{"tool": "lookup_ticket"}, {"name": "check_warranty"}],
    })
    assert pred.actions == ["lookup_ticket", "check_warranty"]
