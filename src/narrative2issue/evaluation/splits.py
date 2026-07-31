"""Train/test split strategies: scenario-disjoint vs random (Section IV-B)."""

from __future__ import annotations

import random
from typing import Literal

SplitStrategy = Literal["scenario_disjoint", "random"]


def assign_split(
    scenario_ids: list[str],
    *,
    strategy: SplitStrategy = "scenario_disjoint",
    train_ratio: float = 0.65,
    dev_ratio: float = 0.085,
    seed: int = 42,
) -> dict[str, str]:
    """
    Assign records to train/dev/test partitions.

    scenario_disjoint: partition by scenario_id before surface realization (paper default).
    random: conventional random split (overestimates macro-F1 by ~5.9 points).
    """
    rng = random.Random(seed)
    unique_scenarios = list(dict.fromkeys(scenario_ids))

    if strategy == "random":
        rng.shuffle(unique_scenarios)
    else:
        unique_scenarios = sorted(unique_scenarios)
        rng.shuffle(unique_scenarios)

    n = len(unique_scenarios)
    n_train = int(n * train_ratio)
    n_dev = int(n * dev_ratio)

    scenario_to_split: dict[str, str] = {}
    for i, sid in enumerate(unique_scenarios):
        if i < n_train:
            scenario_to_split[sid] = "train"
        elif i < n_train + n_dev:
            scenario_to_split[sid] = "dev"
        else:
            scenario_to_split[sid] = "test"

    return {sid: scenario_to_split[sid] for sid in scenario_ids}
