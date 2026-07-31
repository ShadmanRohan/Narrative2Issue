"""Multiseed experiment runner (Section IV-A: five fixed generation and sampling seeds)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


DEFAULT_SEEDS = [42, 123, 456, 789, 1011]


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def aggregate_seed_results(per_seed: dict[int, dict[str, float]]) -> dict[str, Any]:
    """Aggregate metrics across seeds: mean, std, min, max, and per-seed values."""
    if not per_seed:
        return {}

    metric_names = next(iter(per_seed.values())).keys()
    aggregated: dict[str, Any] = {"per_seed": per_seed, "seeds": list(per_seed.keys())}

    for metric in metric_names:
        values = [per_seed[s][metric] for s in per_seed if metric in per_seed[s]]
        if not values:
            continue
        aggregated[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    return aggregated


def check_ranking_stability(
    per_seed_rankings: dict[int, list[str]],
) -> dict[str, Any]:
    """
    Verify model ordering is unchanged across seeds (paper Section IV-A).
    Returns stability flag and per-seed orderings.
    """
    orderings = list(per_seed_rankings.values())
    if not orderings:
        return {"stable": True, "orderings": {}}

    reference = orderings[0]
    stable = all(ranking == reference for ranking in orderings[1:])
    return {
        "stable": stable,
        "reference_ordering": reference,
        "per_seed_orderings": per_seed_rankings,
    }


class MultiseedRunner:
    """Run an evaluation function across multiple seeds and aggregate results."""

    def __init__(self, seeds: list[int] | None = None):
        self.seeds = seeds or DEFAULT_SEEDS

    def run(
        self,
        eval_fn: Callable[[int], dict[str, float]],
        *,
        experiment_name: str = "",
    ) -> dict[str, Any]:
        per_seed: dict[int, dict[str, float]] = {}

        for seed in self.seeds:
            set_seed(seed)
            per_seed[seed] = eval_fn(seed)

        return {
            "experiment": experiment_name,
            "num_seeds": len(self.seeds),
            "seeds": self.seeds,
            "aggregated": aggregate_seed_results(per_seed),
        }

    def run_ranking(
        self,
        ranking_fn: Callable[[int], list[tuple[str, float]]],
        *,
        experiment_name: str = "",
    ) -> dict[str, Any]:
        """Run ranking experiment across seeds and check ordering stability."""
        per_seed_metrics: dict[int, dict[str, float]] = {}
        per_seed_rankings: dict[int, list[str]] = {}

        for seed in self.seeds:
            set_seed(seed)
            ranked = ranking_fn(seed)
            per_seed_rankings[seed] = [name for name, _ in ranked]
            per_seed_metrics[seed] = {name: score for name, score in ranked}

        stability = check_ranking_stability(per_seed_rankings)

        return {
            "experiment": experiment_name,
            "num_seeds": len(self.seeds),
            "seeds": self.seeds,
            "ranking_stability": stability,
            "aggregated": aggregate_seed_results(
                {s: {"top1": v[0][1]} for s, v in per_seed_metrics.items() if v}
            ),
        }
