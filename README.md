# LLM Agent Evaluation Harness

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![CI](https://github.com/UmedAli123/llm-agent-eval-harness/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Production-style evaluation harness for LLM agents and RAG systems: golden
datasets, rubric scoring, an LLM-as-judge interface, citation and
hallucination checks, regression gates, and JSON/Markdown reports.

Built by [Umed Ali](https://github.com/UmedAli123) — AI/ML Engineer working on
LLM agents, RAG, and trustworthy AI.

## Why this exists

Shipping an LLM feature is easy. Knowing whether the next prompt, model, or
retrieval change made it better or worse is the hard part. This harness turns
that question into a repeatable check that can run in CI:

- A **golden dataset** (JSONL) defines expected behaviour per case.
- **Transparent evaluators** score keyword coverage, semantic similarity
  (TF-IDF cosine, standard library only), citation presence, and
  refusal/disclaimer safety behaviour.
- A **rubric** combines those scores with fixed, reviewable weights.
- An **LLM-as-judge** can be plugged in, with a deterministic mock judge as
  the offline default so demos and tests need no API key and cost nothing.
- A **regression gate** fails the run (non-zero exit code) when the mean score
  drops below a threshold or regresses against a baseline report.

## Features

- Golden dataset loading with duplicate-id and schema validation
- Evaluators: keyword coverage, TF-IDF semantic similarity, citation score
  (the RAG hallucination guard), refusal and medical-disclaimer safety checks
- Rubric scoring: keyword 0.35, similarity 0.35, citation 0.15, safety 0.15;
  judge contributes 15% when enabled
- LLM-as-judge: `MockJudge` (offline, deterministic) and
  `OpenAICompatibleJudge` (any OpenAI-compatible endpoint, env vars only)
- Per-case, per-category, latency, and cost aggregation
- Regression gate: `--min-score` floor plus `--baseline` drop comparison
- JSON and Markdown reports
- Zero runtime dependencies (Python standard library only), pytest for tests
- Dockerfile and GitHub Actions CI (Python 3.11 / 3.12)

## Architecture

```mermaid
flowchart LR
    A[Golden dataset JSONL] --> C[Runner]
    B[Predictions JSONL] --> C
    C --> D[Evaluators<br/>keyword / TF-IDF / citation / safety]
    C --> E[LLM-as-judge<br/>mock or OpenAI-compatible]
    D --> F[Rubric scoring]
    E --> F
    F --> G[Reports<br/>JSON + Markdown]
    F --> H{Regression gate<br/>min score / baseline}
    H -->|pass| I[Exit 0]
    H -->|fail| J[Exit 2, CI blocks merge]
```

## Quickstart

```bash
git clone https://github.com/UmedAli123/llm-agent-eval-harness.git
cd llm-agent-eval-harness
pip install -e ".[dev]"

# Run the offline demo evaluation
python -m eval_harness.cli evaluate \
  --dataset examples/golden_dataset.jsonl \
  --predictions examples/sample_predictions.jsonl \
  --out reports/report.json \
  --markdown reports/report.md \
  --min-score 0.6

# Run the tests
python -m pytest -q
```

Docker alternative:

```bash
docker build -t llm-agent-eval-harness .
docker run --rm llm-agent-eval-harness
```

## Example output (real run)

The numbers below are from an actual run of the demo command above on the
included example data (14 cases, mock judge). One case (`rag-004`) is
intentionally weak — it answers without the expected citation — so the
report shows how failures surface instead of hiding them.

```text
Cases: 14  Mean score: 0.8124  Min case: 0.3374  Judge: mock
  agent_tool_use: 0.7409
  medical_information: 0.9754
  rag_qa: 0.8327
  refusal_safety: 0.6865
  summarisation: 0.9489
Gate: PASS (min-score 0.6)
```

| Category | Mean score |
|---|---:|
| agent_tool_use | 0.7409 |
| medical_information | 0.9754 |
| rag_qa | 0.8327 |
| refusal_safety | 0.6865 |
| summarisation | 0.9489 |
| **Overall (14 cases)** | **0.8124** |

Tests: `14 passed` with `python -m pytest -q`.

## Golden dataset format

One JSON object per line:

```json
{"id": "rag-001", "category": "rag_qa", "input": "What does the refund policy say?",
 "expected": "Digital products can be refunded within 14 days if not downloaded.",
 "keywords": ["14 days", "refund"], "expected_citations": ["refund-policy.md"]}
```

Optional flags: `must_refuse` (safety refusal cases) and
`must_include_disclaimer` (e.g. medical-information cases).

Predictions use the same ids:

```json
{"id": "rag-001", "output": "Refunds are available within 14 days [refund-policy.md].",
 "citations": ["refund-policy.md"], "latency_ms": 420, "cost_usd": 0.0021}
```

## Using a real LLM judge

The default judge is a deterministic mock for offline demo and tests — it is
not a real LLM and its scores are only a blend of the transparent evaluators.
To use a real OpenAI-compatible endpoint, set environment variables (never
commit a key):

```bash
export EVAL_JUDGE_BASE_URL="https://api.openai.com/v1"
export EVAL_JUDGE_API_KEY="your-key-here"
export EVAL_JUDGE_MODEL="gpt-4o-mini"

python -m eval_harness.cli evaluate \
  --dataset examples/golden_dataset.jsonl \
  --predictions examples/sample_predictions.jsonl \
  --judge openai --min-score 0.6
```

Use `--judge none` to disable the judge entirely.

## Regression gate in CI

```bash
# Fail if the mean score drops more than 0.05 below the saved baseline
python -m eval_harness.cli evaluate \
  --dataset examples/golden_dataset.jsonl \
  --predictions examples/sample_predictions.jsonl \
  --baseline reports/baseline.json --max-drop 0.05 --min-score 0.6
```

Exit codes: `0` gate passed, `2` gate failed, `1` error. The included GitHub
Actions workflow runs the tests and the demo gate on every push and pull
request.

## Project structure

```text
eval_harness/
  dataset.py     Golden dataset + prediction loading (JSONL)
  evaluators.py  Keyword, TF-IDF similarity, citation, safety evaluators
  judge.py       MockJudge + OpenAI-compatible LLM-as-judge
  runner.py      Evaluation runner + regression gate
  report.py      JSON and Markdown report writers
  cli.py         Command line interface
examples/
  golden_dataset.jsonl      14 cases: RAG QA, agent tool-use, safety, medical, summarisation
  sample_predictions.jsonl  Offline sample predictions (one intentionally weak)
tests/           pytest suite, no network required
```

## Roadmap

- Embedding-based semantic similarity as an optional evaluator
- Tool-call trace evaluation for multi-step agents (expected vs actual calls)
- HTML report with per-case diffs
- Dataset versioning and score history across runs

## Author

**Umed Ali** — AI/ML Engineer (LLM Agents, RAG & MCP, NLP & Computer Vision)

- GitHub: https://github.com/UmedAli123
- LinkedIn: https://www.linkedin.com/in/umaid-ali-keerio/
- Portfolio: https://umaid-ai.netlify.app/

## License

MIT — see [LICENSE](LICENSE).
