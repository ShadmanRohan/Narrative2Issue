"""Register-stratified evaluation (Table VII)."""

from __future__ import annotations

from collections import defaultdict

from narrative2issue.evaluation.metrics import macro_f1


REGISTERS = [
    "standard_bangla",
    "english",
    "romanized_bangla",
    "code_mixed",
    "noisy_bangla",
]


def register_level_metrics(
    predictions: list[str],
    labels: list[str],
    registers: list[str],
) -> dict[str, dict[str, float]]:
    """Macro-F1 per language register."""
    by_register: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"preds": [], "labels": []})

    for pred, label, reg in zip(predictions, labels, registers):
        by_register[reg]["preds"].append(pred)
        by_register[reg]["labels"].append(label)

    results: dict[str, dict[str, float]] = {}
    for reg in REGISTERS:
        if reg not in by_register:
            continue
        data = by_register[reg]
        results[reg] = {
            "macro_f1": macro_f1(data["preds"], data["labels"]) * 100,
            "count": len(data["labels"]),
        }

    return results


def filter_by_register(
    records: list,
    exclude_registers: list[str],
) -> list:
    """Exclude training examples by register (code-mixed ablation, Section IV-C)."""
    exclude = set(exclude_registers)
    return [r for r in records if getattr(r, "register", "") not in exclude]
