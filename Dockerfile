FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY eval_harness ./eval_harness
COPY examples ./examples
RUN pip install --no-cache-dir .
CMD ["python", "-m", "eval_harness.cli", "evaluate", "--dataset", "examples/golden_dataset.jsonl", "--predictions", "examples/sample_predictions.jsonl", "--out", "reports/report.json", "--markdown", "reports/report.md", "--min-score", "0.6"]
