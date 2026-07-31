"""Per-class retrieval metrics (Table V)."""

from __future__ import annotations

from collections import defaultdict

from narrative2issue.evaluation.metrics import hit_at_k, top1_accuracy


def class_level_metrics(
    top1_preds: list[str],
    top3_preds: list[list[str]],
    labels: list[str],
    class_ids: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute top-1 and Hit@3 for each issue class."""
    by_class: dict[str, dict[str, list]] = defaultdict(lambda: {"top1": [], "top3": [], "labels": []})

    for top1, top3, label in zip(top1_preds, top3_preds, labels):
        by_class[label]["top1"].append(top1)
        by_class[label]["top3"].append(top3)
        by_class[label]["labels"].append(label)

    classes = class_ids or sorted(by_class.keys())
    results: dict[str, dict[str, float]] = {}

    all_top1, all_top3, all_labels = [], [], []
    for cls in classes:
        if cls not in by_class:
            continue
        data = by_class[cls]
        labels_c = data["labels"]
        top1_c = data["top1"]
        top3_c = data["top3"]
        results[cls] = {
            "top1": top1_accuracy(top1_c, labels_c) * 100,
            "hit3": hit_at_k(top3_c, labels_c, k=3) * 100,
            "count": len(labels_c),
        }
        all_top1.extend(top1_c)
        all_top3.extend(top3_c)
        all_labels.extend(labels_c)

    if all_labels:
        results["macro_average"] = {
            "top1": top1_accuracy(all_top1, all_labels) * 100,
            "hit3": hit_at_k(all_top3, all_labels, k=3) * 100,
            "count": len(all_labels),
        }

    return results
