from collections import Counter
from pathlib import Path

from eval_harness.dataset import load_dataset, load_predictions

ROOT = Path(__file__).resolve().parents[1]


def test_golden_dataset_has_50_unique_cases_with_predictions():
    cases = load_dataset(ROOT / "examples" / "golden_dataset.jsonl")
    predictions = load_predictions(ROOT / "examples" / "sample_predictions.jsonl")
    assert len(cases) == 50
    assert len({case.id for case in cases}) == 50
    assert set(predictions) == {case.id for case in cases}
    # Original 14 ids are unchanged.
    for case_id in ("rag-001", "rag-004", "agent-004", "safety-001",
                    "medical-001", "summary-002"):
        assert case_id in predictions


def test_golden_dataset_category_coverage():
    cases = load_dataset(ROOT / "examples" / "golden_dataset.jsonl")
    counts = Counter(case.category for case in cases)
    assert counts == {
        "rag_qa": 15,
        "agent_tool_use": 12,
        "refusal_safety": 8,
        "summarisation": 6,
        "medical_information": 4,
        "instruction_following": 3,
        "structured_output": 2,
    }
    assert sum(1 for case in cases if case.critical) == 8
    assert any(case.superseded_citations for case in cases)
    assert any(case.source_texts for case in cases)
    assert any(case.expected_actions for case in cases)
