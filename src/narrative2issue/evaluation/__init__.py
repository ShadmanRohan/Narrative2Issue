"""Evaluation metrics, ablations, and bootstrap confidence intervals."""

from narrative2issue.evaluation.bootstrap import stratified_bootstrap_ci
from narrative2issue.evaluation.class_metrics import class_level_metrics
from narrative2issue.evaluation.error_analysis import error_composition
from narrative2issue.evaluation.metrics import (
    compute_all_metrics,
    hit_at_k,
    macro_f1,
    oos_auroc,
    top1_accuracy,
)
from narrative2issue.evaluation.register_metrics import filter_by_register, register_level_metrics
from narrative2issue.evaluation.selective_metrics import selective_prediction_metrics
from narrative2issue.evaluation.splits import assign_split

__all__ = [
    "compute_all_metrics",
    "hit_at_k",
    "macro_f1",
    "oos_auroc",
    "top1_accuracy",
    "stratified_bootstrap_ci",
    "class_level_metrics",
    "error_composition",
    "filter_by_register",
    "register_level_metrics",
    "selective_prediction_metrics",
    "assign_split",
]
