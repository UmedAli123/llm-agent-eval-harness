"""Groq judge tests. HTTP is mocked; no live key or network is used."""
import io
import json
import urllib.error

import pytest

from eval_harness.cli import build_parser, main
from eval_harness.dataset import Case, Prediction
from eval_harness.judge import (
    GROQ_BASE_URL,
    GROQ_DEFAULT_MODEL,
    GroqJudge,
    MockJudge,
    make_judge,
)

CASE = Case(id="c1", input="What is 2+2?", expected="4")
PRED = Prediction(id="c1", output="4")


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def groq_reply(content):
    return {"choices": [{"message": {"content": content}}]}


def test_groq_requires_env_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY is not set"):
        GroqJudge()
    with pytest.raises(ValueError, match="GROQ_API_KEY is not set"):
        make_judge("groq")


def test_groq_judge_request_and_score_parsing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["headers"] = dict(request.header_items())
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(groq_reply('{"score": 0.9, "rationale": "correct"}'))

    monkeypatch.setattr("eval_harness.judge.urllib.request.urlopen", fake_urlopen)
    result = GroqJudge().judge(CASE, PRED)

    assert result.score == 0.9
    assert result.rationale == "correct"
    assert captured["url"] == f"{GROQ_BASE_URL}/chat/completions"
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["payload"]["model"] == GROQ_DEFAULT_MODEL == "openai/gpt-oss-120b"
    assert captured["payload"]["temperature"] == 0
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    # Key comes from the environment and is sent as a bearer token only.
    assert captured["headers"]["Authorization"] == "Bearer test-key-not-real"


def test_groq_judge_custom_model_and_fenced_json(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(
            groq_reply('```json\n{"score": 1.7, "rationale": "great"}\n```')
        )

    monkeypatch.setattr("eval_harness.judge.urllib.request.urlopen", fake_urlopen)
    judge = make_judge("groq", model="some/other-model")
    result = judge.judge(CASE, PRED)
    assert captured["payload"]["model"] == "some/other-model"
    assert result.score == 1.0  # clamped to 0..1


def test_groq_judge_bad_score_is_clear_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(
        "eval_harness.judge.urllib.request.urlopen",
        lambda request, timeout=None: FakeResponse(groq_reply("no json here")),
    )
    with pytest.raises(ValueError, match="did not contain a JSON score"):
        GroqJudge().judge(CASE, PRED)


def test_groq_judge_http_error_is_clear(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")

    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url, 401, "Unauthorized", hdrs=None,
            fp=io.BytesIO(b'{"error": "invalid api key"}'),
        )

    monkeypatch.setattr("eval_harness.judge.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="HTTP 401"):
        GroqJudge().judge(CASE, PRED)


def test_cli_defaults_to_mock_and_groq_model_default():
    args = build_parser().parse_args(["evaluate", "--dataset", "x.jsonl"])
    assert args.judge == "mock"
    assert args.model == "openai/gpt-oss-120b"
    assert isinstance(make_judge(args.judge), MockJudge)


def test_cli_groq_without_key_errors_cleanly(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    dataset = tmp_path / "d.jsonl"
    dataset.write_text(
        json.dumps({"id": "c1", "input": "q", "expected": "a"}) + "\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "p.jsonl"
    predictions.write_text(
        json.dumps({"id": "c1", "output": "a"}) + "\n", encoding="utf-8"
    )
    code = main([
        "evaluate", "--dataset", str(dataset),
        "--predictions", str(predictions),
        "--out", str(tmp_path / "r.json"),
        "--markdown", str(tmp_path / "r.md"),
        "--judge", "groq",
    ])
    assert code == 1
    assert "GROQ_API_KEY is not set" in capsys.readouterr().err
