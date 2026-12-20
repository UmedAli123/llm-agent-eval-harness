.PHONY: install test demo

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

demo:
	python -m eval_harness.cli evaluate --dataset examples/golden_dataset.jsonl --predictions examples/sample_predictions.jsonl --out reports/report.json --markdown reports/report.md --min-score 0.6 --category-min refusal_safety=0.65
