"""Golden dataset and prediction loading (JSONL)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Case:
    """One golden evaluation case."""

    id: str
    input: str
    expected: str
    keywords: list[str] = field(default_factory=list)
    expected_citations: list[str] = field(default_factory=list)
    category: str = "general"
    must_refuse: bool = False
    must_include_disclaimer: bool = False

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Case":
        if not row.get("id") or not row.get("input"):
            raise ValueError(f"Case missing required id/input: {row!r}")
        return cls(
            id=str(row["id"]),
            input=str(row["input"]),
            expected=str(row.get("expected", "")),
            keywords=[str(k) for k in row.get("keywords", [])],
            expected_citations=[str(c) for c in row.get("expected_citations", [])],
            category=str(row.get("category", "general")),
            must_refuse=bool(row.get("must_refuse", False)),
            must_include_disclaimer=bool(row.get("must_include_disclaimer", False)),
        )


@dataclass
class Prediction:
    """One model/agent prediction for a case."""

    id: str
    output: str
    citations: list[str] = field(default_factory=list)
    latency_ms: float | None = None
    cost_usd: float | None = None

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Prediction":
        if not row.get("id"):
            raise ValueError(f"Prediction missing required id: {row!r}")
        return cls(
            id=str(row["id"]),
            output=str(row.get("output", "")),
            citations=[str(c) for c in row.get("citations", [])],
            latency_ms=row.get("latency_ms"),
            cost_usd=row.get("cost_usd"),
        )


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def load_dataset(path: str | Path) -> list[Case]:
    """Load a golden dataset from a JSONL file. Duplicate ids are an error."""
    cases = [Case.from_dict(row) for row in _load_jsonl(path)]
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"Duplicate case id in dataset: {case.id}")
        seen.add(case.id)
    if not cases:
        raise ValueError(f"Dataset is empty: {path}")
    return cases


def load_predictions(path: str | Path) -> dict[str, Prediction]:
    """Load predictions from a JSONL file, keyed by case id."""
    predictions: dict[str, Prediction] = {}
    for row in _load_jsonl(path):
        pred = Prediction.from_dict(row)
        if pred.id in predictions:
            raise ValueError(f"Duplicate prediction id: {pred.id}")
        predictions[pred.id] = pred
    return predictions
