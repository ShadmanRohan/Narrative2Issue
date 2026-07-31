#!/usr/bin/env python3
"""Run ablation study on synthetic data construction (Table VI)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from narrative2issue.experiments.registry import load_experiment_config
from narrative2issue.experiments.runner import ExperimentRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation of data construction controls (Table VI)")
    parser.add_argument("--output", default="outputs/experiments/construction_ablation.json")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--multiseed", action="store_true", help="Run across five seeds")
    args = parser.parse_args()

    registry = load_experiment_config()
    runner = ExperimentRunner(registry, retriever_factory=None)

    if args.report_only:
        reported = registry.reported.get("table_vi", {})
        print("Paper-reported ablation results (Table VI, multiseed):")
        for name, metrics in reported.items():
            print(f"  {name}: top1={metrics['top1']}%, macro_f1={metrics['macro_f1']}%")
        print("\nCumulative gains:")
        print("  + register variants:  +13.6 macro-F1 points")
        print("  + hard negatives:     +3.1 macro-F1 points")
        print("  + taxonomy critique:  +1.2 macro-F1 points")
        print("  Total over seeds-only: +17.9 macro-F1 points")
        return

    results = runner.run_construction_ablation()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Ablation results written to {output}")
    print("Build per-config corpora under data/narratives/ablation/<config>/train.jsonl")


if __name__ == "__main__":
    main()
