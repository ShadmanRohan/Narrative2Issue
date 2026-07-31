"""Experiment registry and paper-reported reference values."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ExperimentRegistry:
    """Maps experiment names to paper tables and reported results."""

    ALL_EXPERIMENTS = [
        "overall_retrieval",
        "selective_prediction",
        "class_level",
        "construction_ablation",
        "split_leakage",
        "register_robustness",
        "code_mixed_ablation",
        "human_evaluation",
        "error_composition",
        "multiseed_stability",
    ]

    TABLE_MAP = {
        "overall_retrieval": "Table III",
        "selective_prediction": "Table IV",
        "class_level": "Table V",
        "construction_ablation": "Table VI",
        "split_leakage": "Section IV-B",
        "register_robustness": "Table VII (registers)",
        "code_mixed_ablation": "Section IV-C",
        "human_evaluation": "Table VII (human)",
        "error_composition": "Table VIII",
        "multiseed_stability": "Section IV-A",
    }

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.experiments = config.get("experiments", {})
        self.reported = config.get("reported", {})
        self.seeds = config.get("seeds", {}).get("generation_and_sampling", [42, 123, 456, 789, 1011])
        self.multiturn = config.get("multiturn", {})

    def get_experiment(self, name: str) -> dict[str, Any]:
        if name not in self.experiments:
            raise KeyError(f"Unknown experiment: {name}. Available: {self.ALL_EXPERIMENTS}")
        return self.experiments[name]

    def get_reported(self, table_key: str) -> dict[str, Any]:
        return self.reported.get(table_key, {})

    def list_experiments(self) -> list[dict[str, str]]:
        return [
            {
                "name": name,
                "table": self.TABLE_MAP.get(name, ""),
                "description": self.experiments.get(name, {}).get("description", ""),
                "multiseed": str(self.experiments.get(name, {}).get("multiseed", False)),
            }
            for name in self.ALL_EXPERIMENTS
        ]


def load_experiment_config(path: str | Path | None = None) -> ExperimentRegistry:
    path = Path(path or "configs/experiments.yaml")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return ExperimentRegistry(config)
