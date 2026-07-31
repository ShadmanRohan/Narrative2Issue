"""Stratified bootstrap confidence intervals (Section III-C)."""

from __future__ import annotations

import numpy as np


def stratified_bootstrap_ci(
    labels: list[str],
    predictions: list[str],
    *,
    metric_fn,
    n_samples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Compute point estimate and bootstrap CI for a metric.
    Paper: 10,000 stratified bootstrap samples for top-1 accuracy.
    """
    rng = np.random.default_rng(seed)
    labels_arr = np.array(labels)
    preds_arr = np.array(predictions)
    classes = np.unique(labels_arr)

    point = metric_fn(predictions, labels)
    bootstrap_scores: list[float] = []

    for _ in range(n_samples):
        indices = []
        for cls in classes:
            cls_idx = np.where(labels_arr == cls)[0]
            sampled = rng.choice(cls_idx, size=len(cls_idx), replace=True)
            indices.extend(sampled.tolist())
        indices_arr = np.array(indices)
        score = metric_fn(preds_arr[indices_arr].tolist(), labels_arr[indices_arr].tolist())
        bootstrap_scores.append(score)

    alpha = (1 - ci) / 2
    lower = float(np.quantile(bootstrap_scores, alpha))
    upper = float(np.quantile(bootstrap_scores, 1 - alpha))
    return float(point), lower, upper
