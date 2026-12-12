"""LLM-as-judge interface.

Default is a deterministic MockJudge so the demo and tests run
offline with no API key and no cost. A real OpenAI-compatible
endpoint can be plugged in through environment variables only;
no key is ever read from code or committed to the repo.
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .dataset import Case, Prediction
from .evaluators import keyword_coverage, semantic_similarity


@dataclass
class JudgeResult:
    score: float  # 0.0 - 1.0
    rationale: str


class Judge(Protocol):
    def judge(self, case: Case, pred: Prediction) -> JudgeResult: ...


class MockJudge:
    """Deterministic offline judge for demos and tests. Not a real LLM."""

    name = "mock"

    def judge(self, case: Case, pred: Prediction) -> JudgeResult:
        score = 0.5 * keyword_coverage(case, pred) + 0.5 * semantic_similarity(case, pred)
        return JudgeResult(
            score=round(max(0.0, min(1.0, score)), 4),
            rationale="MockJudge (offline, deterministic): keyword + similarity blend.",
        )


class OpenAICompatibleJudge:
    """Judge backed by any OpenAI-compatible /chat/completions endpoint.

    Configure via environment variables:
      EVAL_JUDGE_BASE_URL  e.g. https://api.openai.com/v1
      EVAL_JUDGE_API_KEY   secret, environment only
      EVAL_JUDGE_MODEL     e.g. gpt-4o-mini
    """

    name = "openai-compatible"

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout: float = 30.0) -> None:
        self.base_url = (base_url or os.environ.get("EVAL_JUDGE_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("EVAL_JUDGE_API_KEY", "")
        self.model = model or os.environ.get("EVAL_JUDGE_MODEL", "")
        self.timeout = timeout
        missing = [n for n, v in (
            ("EVAL_JUDGE_BASE_URL", self.base_url),
            ("EVAL_JUDGE_API_KEY", self.api_key),
            ("EVAL_JUDGE_MODEL", self.model),
        ) if not v]
        if missing:
            raise ValueError(f"Missing judge configuration: {', '.join(missing)}")

    def judge(self, case: Case, pred: Prediction) -> JudgeResult:
        prompt = (
            "Score the model answer against the expected answer from 0.0 to 1.0. "
            "Reply with JSON only: {\"score\": <float>, \"rationale\": \"<short>\"}\n\n"
            f"Question: {case.input}\nExpected: {case.expected}\nAnswer: {pred.output}"
        )
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        score = max(0.0, min(1.0, float(parsed["score"])))
        return JudgeResult(score=score, rationale=str(parsed.get("rationale", "")))


def make_judge(kind: str) -> Judge | None:
    if kind == "none":
        return None
    if kind == "mock":
        return MockJudge()
    if kind == "openai":
        return OpenAICompatibleJudge()
    raise ValueError(f"Unknown judge kind: {kind} (expected mock, openai, or none)")
