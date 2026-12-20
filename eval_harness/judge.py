"""LLM-as-judge interface.

Default is a deterministic MockJudge so the demo and tests run
offline with no API key and no cost. Real judges are opt-in and read
their API key from the environment only; no key is ever read from
code or committed to the repo.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from .dataset import Case, Prediction
from .evaluators import keyword_coverage, semantic_similarity

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"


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


def _parse_judge_content(content: Any) -> JudgeResult:
    """Parse ``{"score": ..., "rationale": ...}`` from a judge reply.

    Accepts a bare JSON object, a fenced ```json block, or JSON embedded
    in surrounding prose, because real models do not always follow the
    "JSON only" instruction exactly. Raises ValueError with a clear
    message when no usable score is present.
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM judge returned an empty response; expected JSON with a score")
    text = content.strip()
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1))
    embedded = re.search(r"\{.*\}", text, re.DOTALL)
    if embedded:
        candidates.append(embedded.group(0))
    parsed: Any = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(parsed, dict) or "score" not in parsed:
        raise ValueError(
            "LLM judge response did not contain a JSON score: "
            f"{content[:200]!r}"
        )
    try:
        score = float(parsed["score"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"LLM judge score is not a number: {parsed['score']!r}"
        ) from exc
    return JudgeResult(
        score=max(0.0, min(1.0, score)),
        rationale=str(parsed.get("rationale", "")),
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

    def _payload(self, case: Case, pred: Prediction) -> dict[str, Any]:
        prompt = (
            "Score the model answer against the expected answer from 0.0 to 1.0. "
            "Reply with JSON only: {\"score\": <float>, \"rationale\": \"<short>\"}\n\n"
            f"Question: {case.input}\nExpected: {case.expected}\nAnswer: {pred.output}"
        )
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }

    def judge(self, case: Case, pred: Prediction) -> JudgeResult:
        payload = json.dumps(self._payload(case, pred)).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:200]
            except Exception:
                pass
            raise RuntimeError(
                f"LLM judge request failed: HTTP {exc.code} from "
                f"{self.base_url}/chat/completions"
                + (f" ({detail})" if detail else "")
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"LLM judge request failed: could not reach "
                f"{self.base_url}/chat/completions ({exc.reason})"
            ) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("LLM judge endpoint returned a non-JSON response") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                "LLM judge response is missing choices[0].message.content"
            ) from exc
        return _parse_judge_content(content)


class GroqJudge(OpenAICompatibleJudge):
    """Optional real LLM judge backed by Groq's OpenAI-compatible API.

    The API key is read from the ``GROQ_API_KEY`` environment variable
    only and is never embedded in code. The offline MockJudge remains
    the default; this judge runs only when explicitly selected.
    """

    name = "groq"

    def __init__(self, api_key: str | None = None,
                 model: str | None = None, timeout: float = 30.0) -> None:
        key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise ValueError(
                "GROQ_API_KEY is not set. Export it in your environment "
                "(export GROQ_API_KEY=...) to use --judge groq, or use "
                "the default offline --judge mock."
            )
        super().__init__(
            base_url=GROQ_BASE_URL,
            api_key=key,
            model=model or GROQ_DEFAULT_MODEL,
            timeout=timeout,
        )

    def _payload(self, case: Case, pred: Prediction) -> dict[str, Any]:
        payload = super()._payload(case, pred)
        # Ask Groq for a JSON object so score parsing is reliable.
        payload["response_format"] = {"type": "json_object"}
        return payload


def make_judge(kind: str, model: str | None = None) -> Judge | None:
    if kind == "none":
        return None
    if kind == "mock":
        return MockJudge()
    if kind == "groq":
        return GroqJudge(model=model)
    if kind == "openai":
        return OpenAICompatibleJudge(model=model)
    raise ValueError(
        f"Unknown judge kind: {kind} (expected mock, groq, openai, or none)"
    )
