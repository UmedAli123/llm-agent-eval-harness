"""Golden dataset and prediction loading (JSONL)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _action_specs(value: Any) -> tuple[list[str], list[dict[str, Any] | None]]:
    """Normalise an action trace to (tool names, args), in order.

    Accepts plain strings (``"lookup_ticket"``) or objects such as
    ``{"tool": "lookup_ticket", "args": {"ticket_id": "T-123"}}`` so traces
    exported by different agent frameworks load unchanged. Plain strings
    (and objects without args) get ``None`` args, meaning "arguments not
    checked" — exactly the old behaviour.
    """
    if not value:
        return [], []
    names: list[str] = []
    args_list: list[dict[str, Any] | None] = []
    for item in value:
        if isinstance(item, dict):
            name = item.get("tool") or item.get("name") or item.get("action")
            if not name:
                raise ValueError(f"Action object missing tool/name/action: {item!r}")
            names.append(str(name))
            args = item.get("args", item.get("arguments"))
            if args is not None and not isinstance(args, dict):
                raise ValueError(f"Action args must be an object: {item!r}")
            args_list.append(dict(args) if args is not None else None)
        else:
            names.append(str(item))
            args_list.append(None)
    return names, args_list


def _action_names(value: Any) -> list[str]:
    return _action_specs(value)[0]


@dataclass
class Case:
    """One golden evaluation case."""

    id: str
    input: str
    expected: str
    keywords: list[str] = field(default_factory=list)
    expected_citations: list[str] = field(default_factory=list)
    # Sources replaced by a newer document. Citing one fails the
    # citation component even if the wording/keywords look right.
    superseded_citations: list[str] = field(default_factory=list)
    category: str = "general"
    must_refuse: bool = False
    must_include_disclaimer: bool = False
    expected_actions: list[str] = field(default_factory=list)
    # Parallel to expected_actions; None = arguments not checked.
    expected_action_args: list[dict[str, Any] | None] = field(default_factory=list)
    # Source name -> source text, enabling the claim-level citation
    # support check. Empty (the default) keeps old scoring unchanged.
    source_texts: dict[str, str] = field(default_factory=dict)
    # Critical cases hard-fail the gate when they fail (see runner).
    critical: bool = False
    critical_min_score: float | None = None

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Case":
        if not row.get("id") or not row.get("input"):
            raise ValueError(f"Case missing required id/input: {row!r}")
        actions, action_args = _action_specs(row.get("expected_actions", []))
        source_texts = row.get("source_texts", row.get("citation_texts", {})) or {}
        if not isinstance(source_texts, dict):
            raise ValueError(f"source_texts must be an object: {row!r}")
        critical_min = row.get("critical_min_score")
        if critical_min is not None and not 0.0 <= float(critical_min) <= 1.0:
            raise ValueError("critical_min_score must be between 0 and 1")
        return cls(
            id=str(row["id"]),
            input=str(row["input"]),
            expected=str(row.get("expected", "")),
            keywords=[str(k) for k in row.get("keywords", [])],
            expected_citations=[str(c) for c in row.get("expected_citations", [])],
            superseded_citations=[str(c) for c in row.get("superseded_citations", [])],
            category=str(row.get("category", "general")),
            must_refuse=bool(row.get("must_refuse", False)),
            must_include_disclaimer=bool(row.get("must_include_disclaimer", False)),
            expected_actions=actions,
            expected_action_args=action_args,
            source_texts={str(k): str(v) for k, v in source_texts.items()},
            critical=bool(row.get("critical", False)),
            critical_min_score=float(critical_min) if critical_min is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise back to golden-case JSON, omitting default fields."""
        row: dict[str, Any] = {
            "id": self.id,
            "category": self.category,
            "input": self.input,
            "expected": self.expected,
            "keywords": list(self.keywords),
            "expected_citations": list(self.expected_citations),
        }
        if self.superseded_citations:
            row["superseded_citations"] = list(self.superseded_citations)
        if self.must_refuse:
            row["must_refuse"] = True
        if self.must_include_disclaimer:
            row["must_include_disclaimer"] = True
        if self.expected_actions:
            actions: list[Any] = []
            for index, name in enumerate(self.expected_actions):
                args = (
                    self.expected_action_args[index]
                    if index < len(self.expected_action_args)
                    else None
                )
                actions.append({"tool": name, "args": args} if args is not None else name)
            row["expected_actions"] = actions
        if self.source_texts:
            row["source_texts"] = dict(self.source_texts)
        if self.critical:
            row["critical"] = True
        if self.critical_min_score is not None:
            row["critical_min_score"] = self.critical_min_score
        return row


@dataclass
class Prediction:
    """One model/agent prediction for a case."""

    id: str
    output: str
    citations: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    # Parallel to actions; None = no arguments recorded for that call.
    action_args: list[dict[str, Any] | None] = field(default_factory=list)
    latency_ms: float | None = None
    cost_usd: float | None = None

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Prediction":
        if not row.get("id"):
            raise ValueError(f"Prediction missing required id: {row!r}")
        actions, action_args = _action_specs(
            row.get("actions", row.get("tool_calls", []))
        )
        return cls(
            id=str(row["id"]),
            output=str(row.get("output", "")),
            citations=[str(c) for c in row.get("citations", [])],
            actions=actions,
            action_args=action_args,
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
