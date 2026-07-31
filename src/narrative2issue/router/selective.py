"""Selective prediction router with abstention (Section III-C, Table IV)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RouteDecision = Literal["answer", "abstain"]


@dataclass
class RouterConfig:
    tau: float  # minimum max similarity to answer
    delta: float  # minimum margin between top-1 and top-2 class scores


@dataclass
class RouterResult:
    decision: RouteDecision
    top3: list[tuple[str, float]]
    max_similarity: float
    margin: float
    reason: str = ""


class SelectiveRouter:
    """
    Abstain when max similarity < tau or margin between top-2 scores < delta.
    Thresholds selected on development partition and held fixed for testing.
    """

    def __init__(self, config: RouterConfig):
        self.config = config

    def route(
        self,
        top3: list[tuple[str, float]],
        max_similarity: float,
    ) -> RouterResult:
        if not top3:
            return RouterResult(
                decision="abstain",
                top3=[],
                max_similarity=max_similarity,
                margin=0.0,
                reason="no_candidates",
            )

        margin = top3[0][1] - top3[1][1] if len(top3) > 1 else top3[0][1]

        if max_similarity < self.config.tau:
            return RouterResult(
                decision="abstain",
                top3=top3,
                max_similarity=max_similarity,
                margin=margin,
                reason="below_tau",
            )

        if margin < self.config.delta:
            return RouterResult(
                decision="abstain",
                top3=top3,
                max_similarity=max_similarity,
                margin=margin,
                reason="below_delta",
            )

        return RouterResult(
            decision="answer",
            top3=top3,
            max_similarity=max_similarity,
            margin=margin,
        )


def tune_thresholds(
    dev_predictions: list[dict],
    coverage_target: float = 0.90,
) -> RouterConfig:
    """
    Select tau and delta on development set to meet coverage target.
    Paper: 90% in-scope coverage → 95.1% answered top-1, 84.1% OOS rejection.
    """
    best_tau, best_delta = 0.5, 0.01
    best_config = RouterConfig(tau=best_tau, delta=best_delta)

    for tau in [x * 0.05 for x in range(5, 20)]:
        for delta in [x * 0.01 for x in range(1, 20)]:
            config = RouterConfig(tau=tau, delta=delta)
            router = SelectiveRouter(config)
            in_scope = [p for p in dev_predictions if p.get("in_scope", True)]
            answered = sum(
                1
                for p in in_scope
                if router.route(p["top3"], p["max_similarity"]).decision == "answer"
            )
            coverage = answered / len(in_scope) if in_scope else 0.0
            if abs(coverage - coverage_target) < abs(
                _coverage(dev_predictions, best_config) - coverage_target
            ):
                best_config = config

    return best_config


def _coverage(predictions: list[dict], config: RouterConfig) -> float:
    router = SelectiveRouter(config)
    in_scope = [p for p in predictions if p.get("in_scope", True)]
    if not in_scope:
        return 0.0
    answered = sum(
        1
        for p in in_scope
        if router.route(p["top3"], p["max_similarity"]).decision == "answer"
    )
    return answered / len(in_scope)
