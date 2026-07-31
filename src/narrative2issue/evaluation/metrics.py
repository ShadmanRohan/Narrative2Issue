"""Evaluation metrics (Section III-C)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def top1_accuracy(
    predictions: Sequence[str],
    labels: Sequence[str],
) -> float:
    if not predictions:
        return 0.0
    correct = sum(p == y for p, y in zip(predictions, labels))
    return correct / len(predictions)


def hit_at_k(
    ranked_predictions: Sequence[Sequence[str]],
    labels: Sequence[str],
    k: int = 3,
) -> float:
    """Whether the designated issue appears among the first k ranks."""
    if not ranked_predictions:
        return 0.0
    hits = sum(label in preds[:k] for preds, label in zip(ranked_predictions, labels))
    return hits / len(ranked_predictions)


def macro_f1(
    predictions: Sequence[str],
    labels: Sequence[str],
) -> float:
    if not predictions:
        return 0.0
    return float(f1_score(labels, predictions, average="macro", zero_division=0))


def oos_auroc(
    in_scope_flags: Sequence[bool],
    oos_scores: Sequence[float],
) -> float:
    """
    AUROC for out-of-scope detection.
    Higher scores should indicate in-scope; OOS items are label 0.
    """
    y_true = [1 if in_scope else 0 for in_scope in in_scope_flags]
    if len(set(y_true)) < 2:
        return 0.0
    return float(roc_auc_score(y_true, oos_scores))


def compute_all_metrics(
    *,
    top1_preds: list[str],
    top3_preds: list[list[str]],
    labels: list[str],
    in_scope_flags: list[bool],
    confidence_scores: list[float],
) -> dict[str, float]:
    in_scope_top1 = [p for p, ins in zip(top1_preds, in_scope_flags) if ins]
    in_scope_labels = [y for y, ins in zip(labels, in_scope_flags) if ins]
    in_scope_top3 = [p for p, ins in zip(top3_preds, in_scope_flags) if ins]

    return {
        "top1_accuracy": top1_accuracy(in_scope_top1, in_scope_labels),
        "hit_at_3": hit_at_k(in_scope_top3, in_scope_labels, k=3),
        "macro_f1": macro_f1(in_scope_top1, in_scope_labels),
        "oos_auroc": oos_auroc(in_scope_flags, confidence_scores),
    }
