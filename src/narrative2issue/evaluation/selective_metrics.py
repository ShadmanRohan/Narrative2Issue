"""Selective prediction metrics (Table IV)."""

from __future__ import annotations

from narrative2issue.evaluation.metrics import top1_accuracy
from narrative2issue.router.selective import RouterConfig, SelectiveRouter


def selective_prediction_metrics(
    predictions: list[dict],
    *,
    forced: bool = False,
    router: SelectiveRouter | None = None,
) -> dict[str, float]:
    """
    Compute coverage, answered top-1 accuracy, and OOS rejection rate.

    predictions: list of dicts with keys top3, max_similarity, in_scope, label, top1_pred
    """
    in_scope = [p for p in predictions if p.get("in_scope", True)]
    oos = [p for p in predictions if not p.get("in_scope", True)]

    if forced or router is None:
        answered = in_scope
        answered_top1 = [p["top1_pred"] for p in answered]
        answered_labels = [p["label"] for p in answered]
        return {
            "coverage": 100.0,
            "answered_top1": top1_accuracy(answered_top1, answered_labels) * 100,
            "oos_rejection": 0.0,
        }

    answered_in_scope = []
    for p in in_scope:
        result = router.route(p["top3"], p["max_similarity"])
        if result.decision == "answer":
            answered_in_scope.append(p)

    oos_rejected = sum(
        1
        for p in oos
        if router.route(p["top3"], p["max_similarity"]).decision == "abstain"
    )

    coverage = len(answered_in_scope) / len(in_scope) * 100 if in_scope else 0.0
    answered_top1_preds = [p["top1_pred"] for p in answered_in_scope]
    answered_labels = [p["label"] for p in answered_in_scope]
    oos_rejection = oos_rejected / len(oos) * 100 if oos else 0.0

    return {
        "coverage": coverage,
        "answered_top1": top1_accuracy(answered_top1_preds, answered_labels) * 100,
        "oos_rejection": oos_rejection,
    }


def build_router_from_dev(
    dev_predictions: list[dict],
    coverage_target: float = 0.90,
) -> SelectiveRouter:
    from narrative2issue.router.selective import tune_thresholds

    config = tune_thresholds(dev_predictions, coverage_target=coverage_target)
    return SelectiveRouter(config)
