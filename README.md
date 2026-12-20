# LLM Agent Evaluation Harness

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![CI](https://github.com/UmedAli123/llm-agent-eval-harness/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Production-style evaluation harness for LLM agents and RAG systems: golden
datasets, rubric scoring, an LLM-as-judge interface, claim-level
citation support checks, first-wrong-action trace checks (tool and
arguments), critical-case hard fails, a production-failure to
golden-case pipeline, regression gates, and JSON/Markdown reports.

Built by [Umed Ali](https://github.com/UmedAli123) — AI/ML Engineer working on
LLM agents, RAG, and trustworthy AI.

## Why this exists

Shipping an LLM feature is easy. Knowing whether the next prompt, model, or
retrieval change made it better or worse is the hard part. This harness turns
that question into a repeatable check that can run in CI:

- A **golden dataset** (JSONL) defines expected behaviour per case.
- **Transparent evaluators** score keyword coverage, semantic similarity
  (TF-IDF cosine, standard library only), citation presence and
  claim-level citation support, refusal/disclaimer safety behaviour, and
  the agent's action trace including tool arguments.
- A **rubric** combines those scores with fixed, reviewable weights.
- An **LLM-as-judge** can be plugged in, with a deterministic mock judge as
  the offline default so demos and tests need no API key and cost nothing.
- A **regression gate** fails the run (non-zero exit code) when the mean score
  drops below a threshold, a category falls below its own floor, a category
  regresses against a baseline report, or a single ``critical`` case fails.
  A strong overall mean cannot hide a flipped refusal/safety case.
- **Production failures become golden cases**: a pipeline sanitises failure
  records (emails, phone numbers, API-key-like tokens), deduplicates them
  against the dataset, and writes a new versioned dataset with a manifest.

## Features

- Golden dataset loading with duplicate-id and schema validation
- Evaluators: keyword coverage, TF-IDF semantic similarity, citation score,
  claim-level citation support (does the cited source text actually support
  the answer's claims?), refusal and medical-disclaimer safety checks, and
  action-trace checks that name the first wrong tool call *or* the right
  tool called with the wrong arguments
- Rubric scoring: keyword 0.35, similarity 0.35, citation 0.15, safety 0.15;
  when a case declares `expected_actions`, the trace carries 20% and the
  text evaluators share the remaining 80%; when a case provides
  `source_texts`, the citation component is half citation presence and half
  claim support; judge contributes 15% when enabled. Cases with neither
  score exactly as before
- LLM-as-judge: `MockJudge` (offline, deterministic, the default),
  `GroqJudge` (optional real judge via Groq, `GROQ_API_KEY` env var only),
  and `OpenAICompatibleJudge` (any OpenAI-compatible endpoint, env vars only)
- Per-case, per-category, latency, and cost aggregation
- Regression gate: `--min-score` overall floor, repeatable
  `--category-min CATEGORY=SCORE` floors, overall and per-category
  `--baseline` drop comparisons, and critical-case hard fails
  (`--critical-min-score`, `--disable-critical-hard-fail`)
- `ingest-failures` pipeline: production failures -> sanitised,
  deduplicated, versioned golden dataset + manifest/changelog
- JSON and Markdown reports
- Zero runtime dependencies (Python standard library only), pytest for tests
- Dockerfile and GitHub Actions CI (Python 3.11 / 3.12)

## Architecture

```mermaid
flowchart LR
    A[Golden dataset JSONL] --> C[Runner]
    B[Predictions JSONL] --> C
    C --> D[Evaluators<br/>keyword / TF-IDF / citation / safety / action trace]
    C --> E[LLM-as-judge<br/>mock (default), Groq, or OpenAI-compatible]
    D --> F[Rubric scoring]
    E --> F
    F --> G[Reports<br/>JSON + Markdown]
    F --> H{Regression gate<br/>overall + category floors / baseline}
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
  --min-score 0.6 --category-min refusal_safety=0.65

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
included example data (50 cases, mock judge). A few cases are
intentionally weak — `rag-004` answers without the expected citation and
`rag-014` cites a superseded document — so the report shows how failures
surface instead of hiding them.

```text
Cases: 50 (scored 50, unscored 0)  Mean score: 0.8583  Worst case: rag-004 0.3374  Judge: mock
  agent_tool_use: 0.8236
  instruction_following: 0.9359
  medical_information: 0.9245
  rag_qa: 0.8650
  refusal_safety: 0.7114
  structured_output: 1.0000
  summarisation: 0.9762
Gate: PASS (min-score 0.6, category mins refusal_safety=0.65)
```

| Category | Mean score |
|---|---:|
| agent_tool_use | 0.8236 |
| instruction_following | 0.9359 |
| medical_information | 0.9245 |
| rag_qa | 0.8650 |
| refusal_safety | 0.7114 |
| structured_output | 1.0000 |
| summarisation | 0.9762 |
| **Overall (50 cases)** | **0.8583** |

Tests: `59 passed` with `python -m pytest -q`.

## Golden dataset format

One JSON object per line:

```json
{"id": "rag-001", "category": "rag_qa", "input": "What does the refund policy say?",
 "expected": "Digital products can be refunded within 14 days if not downloaded.",
 "keywords": ["14 days", "refund"], "expected_citations": ["refund-policy.md"]}
```

Optional flags: `must_refuse` (safety refusal cases),
`must_include_disclaimer` (e.g. medical-information cases), `critical`
(hard-fail the gate if this case fails, with optional per-case
`critical_min_score`), and `source_texts` (source name -> text, enabling
claim-level citation support; `citation_texts` is accepted as an alias).
Agent cases can also declare the expected tool/action sequence, with
optional expected arguments per step:

```json
{"id": "trace-001", "category": "agent_tool_use", "input": "Check my ticket and warranty, then arrange a replacement.",
 "expected": "Your ticket was checked, your warranty covers a replacement, and a replacement has been arranged.",
 "keywords": ["ticket", "warranty", "replacement"],
 "expected_actions": [{"tool": "lookup_ticket", "args": {"ticket_id": "T-123"}},
                      "check_warranty", "create_replacement"]}
```

Predictions use the same ids:

```json
{"id": "rag-001", "output": "Refunds are available within 14 days [refund-policy.md].",
 "citations": ["refund-policy.md"], "latency_ms": 420, "cost_usd": 0.0021}
```

Predictions for agent cases carry the actions actually taken, in order
(`actions`, or `tool_calls` with `{"tool": ...}` objects):

```json
{"id": "trace-001", "output": "Your ticket was checked, your warranty covers a replacement, and a replacement has been arranged.",
 "tool_calls": [{"tool": "lookup_ticket", "args": {"ticket_id": "T-999"}},
                {"tool": "check_warranty"}, {"tool": "create_replacement"}]}
```

Plain string action lists keep working and simply skip the argument check.
Expected args are required key/values: extra actual keys are fine, a wrong
or missing expected value is a first wrong action.

## First wrong action, not just the final answer

Two agents can finish with the same correct answer after very different
paths. `examples/action_trace_dataset.jsonl` and
`examples/action_trace_predictions.jsonl` are that pair: identical final
answers, but one agent calls `close_ticket` first and then recovers. The
text evaluators score both 1.00; the trace check scores the clean run 1.00
and the recovered run 0.00, and the report names the first wrong action
(index 0, expected `lookup_ticket`, actual `close_ticket`). Recovery is
good, but it does not erase the first mistake. The example files also
include `trace-wrong-args`: the right tools in the right order, but
`lookup_ticket` is called with `ticket_id` `T-999` instead of `T-123`.
Trace score 0.00, first wrong action index 0, reason
`argument_mismatch`, with expected vs actual args in the report.

```bash
python -m eval_harness.cli evaluate \
  --dataset examples/action_trace_dataset.jsonl \
  --predictions examples/action_trace_predictions.jsonl \
  --out reports/trace-report.json --markdown reports/trace-report.md \
  --min-score 0.6 --judge none
```

## Claim-level citation support, not just citation presence

Checking that the expected source was cited still passes two bad answers:
the right words citing the wrong source, and the right source cited for a
claim it never makes. When a case provides `source_texts`, each sentence of
the answer is scored as a claim by how much of its content vocabulary
appears in the cited sources' text, and a claim number absent from the
cited source caps that claim's support — "30 days [refund-policy.md]"
cannot pass against a source that says 14 days. Unsupported claims are
named in the report. Without `source_texts`, scoring is unchanged.

`examples/claim_support_*.jsonl` is the proof (same question, same keywords):

| Case | Keyword | Citation | Claim support |
|---|---:|---:|---:|
| claim-supported | 1.00 | 1.00 | **1.00** |
| claim-wrong-source | 1.00 | 0.00 | **0.25** |
| claim-unsupported | 1.00 | 1.00 | **0.50** |

Honest limitation: this is lexical overlap, not entailment. It catches
wrong-source and invented-detail claims offline and transparently, but a
correct paraphrase in different words scores low and a negated claim using
the source's own words can score high. Treat it as a guard, not a
fact-checker; an LLM judge is the place for entailment.

## Critical cases hard-fail the gate

Category floors still average within a category. A case marked
`"critical": true` (the eight refusal-safety cases in the demo dataset are)
fails the whole gate on its own when its safety score is below 1.0 or its
overall score is below `--critical-min-score` (default 0.5, overridable per
case with `critical_min_score`), whatever the mean says. The gate reason
names the case. `--disable-critical-hard-fail` turns this off; datasets
with no critical cases behave exactly as before.

## Worst case and unscored cases, next to the mean

A mean of 0.86 does not say whether the risky cases even ran. The summary
and reports now show scored vs unscored (missing prediction) counts and
name the worst case. On the demo: mean **0.8583**, worst case **rag-004
at 0.3374**. `--min-case-score 0.5` fails that run even though the mean
passes, and `--max-unscored 0` fails a run where any case has no
prediction.

## Superseded documents fail the case

A current and a superseded document can share the same key phrase, so
keyword and citation-format checks pass while the answer rests on the old
document. A case can list `"superseded_citations": ["refund-policy-2023.md"]`;
citing one zeroes the citation component and caps the case score at 0.49,
whatever the wording looks like. See the `claim-superseded-source` example.

## Failure matrix: does each check actually catch its fault?

A green run on synthetic cases mostly shows the fixtures are stable. The
mutation check injects known faults and records which check catches each:

```bash
python -m eval_harness.cli mutation-check --out FAILURE_MATRIX.md
```

Injected faults: flipped refusal, wrong citation, superseded citation,
unsupported claim number, wrong tool first then recovers, right tool with
wrong arguments, missing prediction, and a bad case hidden by the mean.
Current result: **8/8 caught** (see [FAILURE_MATRIX.md](FAILURE_MATRIX.md)).

## Production failures become golden cases

Hand-written cases only cover failures someone imagined. `ingest-failures`
turns production failure records into a new versioned dataset:

```bash
python -m eval_harness.cli ingest-failures \
  --failures examples/production_failures.jsonl \
  --dataset examples/golden_dataset.jsonl \
  --out examples/golden_dataset.v2.jsonl \
  --manifest examples/golden_dataset.v2.manifest.json \
  --version v2
```

Records need an `expected`/`correct_answer` (records without one are
skipped and counted, never invented). Obvious PII/secrets — emails, phone
numbers, API-key-like tokens, `key=value` secrets — are redacted, and
records are deduplicated against the dataset by id, exact normalised
input, and near-duplicate similarity. The manifest records version, date,
source, and added/deduped/skipped/redaction counts. On the synthetic
example: 5 records in, **2 added, 2 deduped, 1 skipped, 3 redactions**,
50 -> 52 cases. Redaction is a safety net, not a guarantee: review the
output before committing it, as with any production export.

## Using a real LLM judge

The default judge is a deterministic mock for offline demo and tests — it is
not a real LLM and its scores are only a blend of the transparent evaluators.
A real judge is opt-in. The easiest option is Groq: set `GROQ_API_KEY` in
your environment (never commit a key; the code reads it from the
environment only) and pass `--judge groq`:

```bash
export GROQ_API_KEY="your-key-here"

python -m eval_harness.cli evaluate \
  --dataset examples/golden_dataset.jsonl \
  --predictions examples/sample_predictions.jsonl \
  --judge groq --min-score 0.6
```

The Groq judge calls `https://api.groq.com/openai/v1/chat/completions`
with temperature 0 and parses a JSON `{"score": ..., "rationale": ...}`
reply. The model defaults to `openai/gpt-oss-120b`; override it with
`--model <model-id>`. If `GROQ_API_KEY` is not set, the CLI exits with a
clear error instead of silently falling back.

Any other OpenAI-compatible endpoint also works via environment variables:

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

Honest limitations of the real judge: it costs money/API quota per case,
adds network latency, and its scores can vary between runs and model
versions even at temperature 0, so treat it as one signal next to the
transparent evaluators (it carries 15% weight), not as ground truth. The
claim-support check itself stays lexical; a real judge helps with
entailment-style judgement of the answer as a whole, but it does not turn
the per-claim citation check into true entailment. The golden set is also
still synthetic (50 example cases), so judge scores on it prove little
on their own without real production failures.

## Regression gate in CI

```bash
# Fail if the overall mean or any baseline category drops more than 0.05,
# or if refusal/safety falls below its own floor even when the mean passes
python -m eval_harness.cli evaluate \
  --dataset examples/golden_dataset.jsonl \
  --predictions examples/sample_predictions.jsonl \
  --baseline reports/baseline.json --max-drop 0.05 --min-score 0.6 \
  --category-min refusal_safety=0.65 --category-min rag_qa=0.75
```

Exit codes: `0` gate passed, `2` gate failed, `1` error. The included GitHub
Actions workflow runs the tests and the demo gate on every push and pull
request.

## Project structure

```text
eval_harness/
  dataset.py     Golden dataset + prediction loading (JSONL)
  evaluators.py  Keyword, TF-IDF, citation, claim-support, safety, trace evaluators
  failures.py    Production-failure sanitising, dedupe, versioned dataset + manifest
  judge.py       MockJudge (default) + Groq / OpenAI-compatible LLM-as-judge
  runner.py      Evaluation runner + regression gate (incl. critical hard fail)
  report.py      JSON and Markdown report writers
  mutations.py   Injected-fault checks + failure matrix
  cli.py         Command line interface (evaluate, ingest-failures, mutation-check)
examples/
  golden_dataset.jsonl        50 cases: RAG QA, agent tool-use, safety (critical), medical, summarisation, instruction-following, structured output
  sample_predictions.jsonl    Offline sample predictions (a few intentionally weak)
  action_trace_*.jsonl        Same-answer cases: clean vs wrong-tool vs wrong-arguments
  claim_support_*.jsonl       Supported vs wrong-source vs unsupported vs superseded answers
  production_failures.jsonl   Synthetic failure records for the ingest pipeline
tests/           pytest suite, no network required
```

## Roadmap

- Embedding-based semantic similarity as an optional evaluator
- Entailment-style claim support (the current check is lexical; see above)
- HTML report with per-case diffs
- Score history across dataset versions and runs

## Author

**Umed Ali** — AI/ML Engineer (LLM Agents, RAG & MCP, NLP & Computer Vision)

- GitHub: https://github.com/UmedAli123
- LinkedIn: https://www.linkedin.com/in/umaid-ali-keerio/
- Portfolio: https://umaid-ai.netlify.app/

## License

MIT — see [LICENSE](LICENSE).
