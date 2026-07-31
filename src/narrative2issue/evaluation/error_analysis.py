"""Top-1 error composition analysis (Table VIII)."""

from __future__ import annotations

from collections import Counter
from typing import Literal

ErrorType = Literal[
    "adjacent_boundary",
    "missing_decisive_fact",
    "romanization_noise",
    "other_retrieval_error",
]

ERROR_TYPES: list[ErrorType] = [
    "adjacent_boundary",
    "missing_decisive_fact",
    "romanization_noise",
    "other_retrieval_error",
]

# Neighbouring class pairs from taxonomy (Section IV-A)
ADJACENT_PAIRS = {
    frozenset({"termination", "retrenchment"}),
    frozenset({"wages_deductions", "hours_overtime"}),
    frozenset({"accident_compensation", "safety_health"}),
    frozenset({"termination", "union_disputes"}),
    frozenset({"retrenchment", "union_disputes"}),
    frozenset({"leave_holidays", "maternity"}),
    frozenset({"service_records", "wages_deductions"}),
    frozenset({"safety_health", "child_employment"}),
}


def classify_error(
    *,
    true_label: str,
    top1_pred: str,
    top3_preds: list[str],
    register: str,
    text: str,
) -> ErrorType:
    """Heuristic error coding matching paper categories (Table VIII)."""
    if true_label in top3_preds[1:3] if len(top3_preds) > 1 else []:
        pair = frozenset({true_label, top1_pred})
        if pair in ADJACENT_PAIRS or top1_pred != true_label:
            return "adjacent_boundary"

    if register in ("romanized_bangla", "noisy_bangla"):
        return "romanization_noise"

    if len(text.split()) < 8:
        return "missing_decisive_fact"

    if top1_pred != true_label:
        return "other_retrieval_error"

    return "other_retrieval_error"


def error_composition(
    records: list[dict],
) -> dict[str, dict[str, float]]:
    """
    Analyze top-1 errors on in-scope test set.

    records: dicts with true_label, top1_pred, top3_preds, register, text
    """
    errors = [r for r in records if r["top1_pred"] != r["true_label"]]
    total_errors = len(errors)

    if total_errors == 0:
        return {et: {"count": 0, "share": 0.0} for et in ERROR_TYPES}

    counts: Counter[str] = Counter()
    for r in errors:
        error_type = classify_error(
            true_label=r["true_label"],
            top1_pred=r["top1_pred"],
            top3_preds=r.get("top3_preds", []),
            register=r.get("register", ""),
            text=r.get("text", ""),
        )
        counts[error_type] += 1

    return {
        et: {
            "count": counts.get(et, 0),
            "share": counts.get(et, 0) / total_errors * 100,
        }
        for et in ERROR_TYPES
    }
