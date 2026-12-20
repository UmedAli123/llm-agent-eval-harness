"""Production-failure -> golden-case pipeline.

Hand-written golden cases only cover failures someone imagined. This
module turns real production failure records (JSONL) into new golden
cases so the dataset grows from what actually broke:

1. Sanitise: obvious PII/secrets (emails, phone numbers, API-key-like
   tokens, ``key=value`` secrets) are redacted before anything is kept.
   This is a safety net, not a guarantee — review the output before
   committing it, exactly as you would review any production export.
2. Deduplicate: against the existing dataset and within the batch, by
   id, by exact normalised input, and by token-set similarity.
3. Convert: records need an expected/corrected answer; records without
   one are skipped and counted, never invented.
4. Version: the full new dataset (existing + added) is written with a
   manifest recording version, date, source, and added/deduped/skipped
   counts, so dataset changes are reviewable like code changes.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from .dataset import Case, _load_jsonl, load_dataset
from .evaluators import STOPWORDS, _tokens

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# sk-..., AKIA..., Bearer ..., and long opaque tokens.
_API_KEY = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,})\b"
)
_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_SECRET_KV = re.compile(
    r"\b(api[_-]?key|password|passwd|secret|token)\s*[:=]\s*\S+",
    re.IGNORECASE,
)
_PHONE_CANDIDATE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def _redact_phone(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    # Only redact when it really looks like a phone number, so dates,
    # prices, and short ids survive.
    return "[REDACTED_PHONE]" if 9 <= len(digits) <= 15 else match.group(0)


def sanitize_text(text: str) -> tuple[str, int]:
    """Redact obvious PII/secrets. Returns (clean text, redaction count)."""
    count = 0

    def sub(pattern: re.Pattern[str], replacement: Any, value: str) -> str:
        nonlocal count
        value, n = pattern.subn(replacement, value)
        count += n
        return value

    text = sub(_EMAIL, "[REDACTED_EMAIL]", text)
    text = sub(_API_KEY, "[REDACTED_API_KEY]", text)
    text = sub(_BEARER, "Bearer [REDACTED_TOKEN]", text)
    text = sub(_SECRET_KV, lambda m: f"{m.group(1)}=[REDACTED]", text)
    # Count phone redactions separately: candidates that are not phone
    # numbers are left untouched and must not inflate the count.
    def phone_sub(match: re.Match[str]) -> str:
        nonlocal count
        replaced = _redact_phone(match)
        if replaced != match.group(0):
            count += 1
        return replaced

    text = _PHONE_CANDIDATE.sub(phone_sub, text)
    return text, count


def _sanitize_value(value: Any) -> tuple[Any, int]:
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        total, out = 0, []
        for item in value:
            clean, n = _sanitize_value(item)
            out.append(clean)
            total += n
        return out, total
    if isinstance(value, dict):
        total, out = 0, {}
        for key, item in value.items():
            clean, n = _sanitize_value(item)
            out[key] = clean
            total += n
        return out, total
    return value, 0


def normalize_input(text: str) -> str:
    """Normalised form for duplicate detection (redacted, tokenised)."""
    clean, _ = sanitize_text(text)
    return " ".join(_tokens(clean))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _derive_keywords(expected: str, limit: int = 5) -> list[str]:
    keywords: list[str] = []
    for token in _tokens(expected):
        if token in STOPWORDS or len(token) <= 2 or token in keywords:
            continue
        keywords.append(token)
        if len(keywords) >= limit:
            break
    return keywords


def failure_to_case_dict(row: dict[str, Any]) -> tuple[dict[str, Any] | None, int, str]:
    """Convert one failure record to a golden-case dict.

    Returns (case_dict or None, redaction count, skip reason).
    """
    case_id = str(row.get("id") or "").strip()
    user_input = row.get("input") or row.get("question") or row.get("prompt") or ""
    expected = (
        row.get("expected")
        or row.get("expected_output")
        or row.get("correct_answer")
        or row.get("corrected_output")
        or ""
    )
    if not case_id or not str(user_input).strip():
        return None, 0, "missing id/input"
    if not str(expected).strip():
        return None, 0, "missing expected/corrected answer"
    case: dict[str, Any] = {
        "id": case_id,
        "category": str(row.get("category") or "production_failure"),
        "input": str(user_input),
        "expected": str(expected),
        "keywords": [str(k) for k in row.get("keywords", [])]
        or _derive_keywords(str(expected)),
        "expected_citations": [str(c) for c in row.get("expected_citations", [])],
    }
    for flag in ("must_refuse", "must_include_disclaimer", "critical"):
        if row.get(flag):
            case[flag] = True
    if row.get("critical_min_score") is not None:
        case["critical_min_score"] = row["critical_min_score"]
    if row.get("expected_actions"):
        case["expected_actions"] = row["expected_actions"]
    source_texts = row.get("source_texts", row.get("citation_texts"))
    if source_texts:
        case["source_texts"] = source_texts
    clean, redactions = _sanitize_value(case)
    # Validate through the real loader path so a bad record fails here,
    # not later when the dataset is used.
    Case.from_dict(clean)
    return clean, redactions, ""


def convert_failures(
    failure_rows: list[dict[str, Any]],
    existing_cases: list[Case],
    *,
    version: str,
    source: str = "production",
    on_date: str | None = None,
    similarity_threshold: float = 0.9,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge failure records into a new versioned dataset.

    Returns (full dataset as case dicts, manifest). Existing cases are
    kept first and unchanged; only genuinely new failures are appended.
    """
    if not 0.0 < similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be in (0, 1]")
    seen_ids = {case.id for case in existing_cases}
    seen_inputs: dict[str, str] = {}
    seen_token_sets: list[tuple[str, set[str]]] = []
    for case in existing_cases:
        normalized = normalize_input(case.input)
        seen_inputs.setdefault(normalized, case.id)
        seen_token_sets.append((case.id, set(normalized.split())))

    added: list[dict[str, Any]] = []
    deduped: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    redactions = 0
    for row in failure_rows:
        case_dict, n_redacted, skip_reason = failure_to_case_dict(row)
        redactions += n_redacted
        record_id = str(row.get("id") or "?")
        if case_dict is None:
            skipped.append({"id": record_id, "reason": skip_reason})
            continue
        if case_dict["id"] in seen_ids:
            deduped.append({"id": case_dict["id"], "reason": "duplicate id"})
            continue
        normalized = normalize_input(case_dict["input"])
        if normalized in seen_inputs:
            deduped.append({
                "id": case_dict["id"],
                "reason": f"same input as {seen_inputs[normalized]}",
            })
            continue
        tokens = set(normalized.split())
        near = next(
            (cid for cid, other in seen_token_sets
             if _jaccard(tokens, other) >= similarity_threshold),
            None,
        )
        if near is not None:
            deduped.append({
                "id": case_dict["id"],
                "reason": f"near-duplicate input of {near}",
            })
            continue
        added.append(case_dict)
        seen_ids.add(case_dict["id"])
        seen_inputs[normalized] = case_dict["id"]
        seen_token_sets.append((case_dict["id"], tokens))

    dataset = [case.to_dict() for case in existing_cases] + added
    manifest: dict[str, Any] = {
        "version": version,
        "date": on_date or date.today().isoformat(),
        "source": source,
        "existing_cases": len(existing_cases),
        "input_records": len(failure_rows),
        "added_count": len(added),
        "deduped_count": len(deduped),
        "skipped_count": len(skipped),
        "redactions": redactions,
        "total_cases": len(dataset),
        "added_ids": [case["id"] for case in added],
        "deduped": deduped,
        "skipped": skipped,
    }
    return dataset, manifest


def ingest_failures(
    failures_path: str | Path,
    dataset_path: str | Path,
    out_path: str | Path,
    manifest_path: str | Path,
    *,
    version: str,
    source: str = "production",
    on_date: str | None = None,
    similarity_threshold: float = 0.9,
) -> dict[str, Any]:
    """Read failures + existing dataset, write versioned dataset + manifest."""
    if Path(out_path).resolve() == Path(dataset_path).resolve():
        raise ValueError("output dataset must differ from the input dataset")
    failure_rows = _load_jsonl(failures_path)
    existing_cases = load_dataset(dataset_path)
    dataset, manifest = convert_failures(
        failure_rows,
        existing_cases,
        version=version,
        source=source,
        on_date=on_date,
        similarity_threshold=similarity_threshold,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(case) + "\n" for case in dataset), encoding="utf-8"
    )
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
