#!/usr/bin/env python3
"""
Run all paper experiments, ablations, multiseed, and multiturn pipelines.

Experiments (see configs/experiments.yaml):
  - overall_retrieval       Table III   (6 baselines, multiseed)
  - selective_prediction    Table IV    (forced vs threshold routing)
  - class_level             Table V     (per-class top-1 / Hit@3)
  - construction_ablation   Table VI    (4 cumulative data configs, multiseed)
  - split_leakage           Section IV-B (random vs scenario-disjoint)
  - register_robustness     Table VII   (5 registers, multiseed)
  - code_mixed_ablation     Section IV-C (with/without code-mixed training)
  - human_evaluation        Table VII   (practitioner + lay-user review)
  - error_composition       Table VIII  (top-1 error types)
  - multiseed_stability     Section IV-A (ordering across 5 seeds)
  - multiturn_taxonomy      Section III-A (3 propose → critique → merge)
  - multiturn_narrative     Section III-B (generate → verify)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from narrative2issue.experiments.registry import load_experiment_config
from narrative2issue.experiments.runner import ExperimentRunner


def build_retriever_factory(config_dir: str):
    from narrative2issue.api.client import get_openai_client
    from narrative2issue.retrieval.baselines import BM25Retriever, TfidfSvmRetriever
    from narrative2issue.retrieval.dense import build_dense_retriever
    from narrative2issue.retrieval.openai_embeddings import OpenAIEmbeddingRetriever
    from narrative2issue.utils.config import load_config

    cfg = load_config(config_dir)

    def factory(model_key: str):
        builders = {
            "bm25": lambda: BM25Retriever(),
            "tfidf_svm": lambda: TfidfSvmRetriever(),
            "labse": lambda: build_dense_retriever("labse", cfg["models"]),
            "me5_large_instruct": lambda: build_dense_retriever("me5_large_instruct", cfg["models"]),
            "bge_m3": lambda: build_dense_retriever("bge_m3", cfg["models"]),
            "text_embedding_3_large": lambda: OpenAIEmbeddingRetriever(get_openai_client()),
        }
        return builders[model_key]()

    return factory


def print_report(results: dict) -> None:
    mode = results.get("mode", "")
    if mode == "report_only" or "overall_retrieval" in results:
        print("\n=== Table III: Overall Retrieval (scenario-disjoint) ===")
        table_iii = results.get("overall_retrieval", {})
        for model, metrics in table_iii.items():
            if isinstance(metrics, dict):
                print(f"  {model}: {metrics}")

    if "selective_prediction" in results:
        print("\n=== Table IV: Selective Prediction ===")
        sp = results["selective_prediction"]
        for setting, metrics in sp.items():
            if isinstance(metrics, dict) and "table" not in metrics:
                print(f"  {setting}: {metrics}")

    if "class_level" in results:
        print("\n=== Table V: Class-Level Performance ===")
        cl = results.get("class_level", {})
        classes = cl.get("classes", cl)
        for cls, metrics in classes.items():
            if isinstance(metrics, dict):
                print(f"  {cls}: {metrics}")

    if "construction_ablation" in results:
        print("\n=== Table VI: Construction Ablation ===")
        ab = results.get("construction_ablation", {})
        configs = ab.get("configs", ab)
        for name, metrics in configs.items():
            reported = metrics.get("reported", metrics) if isinstance(metrics, dict) else metrics
            print(f"  {name}: {reported}")

    if "split_leakage" in results:
        print("\n=== Split Leakage (random vs scenario-disjoint) ===")
        print(f"  {results['split_leakage']}")

    if "register_robustness" in results:
        print("\n=== Table VII: Register Robustness ===")
        print(f"  {results['register_robustness']}")

    if "code_mixed_ablation" in results:
        print("\n=== Code-Mixed Training Ablation ===")
        print(f"  {results['code_mixed_ablation']}")

    if "human_evaluation" in results:
        print("\n=== Table VII: Human Evaluation ===")
        print(f"  {results['human_evaluation']}")

    if "error_composition" in results:
        print("\n=== Table VIII: Error Composition ===")
        ec = results.get("error_composition", {})
        errors = ec.get("errors", ec)
        for et, stats in errors.items():
            if isinstance(stats, dict):
                print(f"  {et}: {stats}")

    if "multiseed_stability" in results:
        print("\n=== Multiseed Stability (5 seeds) ===")
        print(f"  {results['multiseed_stability']}")

    if "multiturn" in results:
        print("\n=== Multiturn Pipeline Definitions ===")
        for pipeline, spec in results["multiturn"].items():
            print(f"  {pipeline}: {spec.get('description', '')}")
            for turn in spec.get("turns", []):
                print(f"    - {turn.get('id', turn)}")

    if "seeds" in results:
        print(f"\nSeeds: {results['seeds']}")


def run_multiturn_demo(config_dir: str) -> dict:
    """Demonstrate multiturn taxonomy pipeline structure (no API call without data)."""
    registry = load_experiment_config()
    return {
        "multiturn_taxonomy": registry.multiturn.get("taxonomy", {}),
        "multiturn_narrative": registry.multiturn.get("narrative", {}),
        "note": "Run scripts/extract_taxonomy.py for live multiturn taxonomy extraction",
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run Narrative2Issue paper experiments")
    parser.add_argument(
        "--experiment",
        choices=[
            "all",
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
            "multiturn",
            "list",
        ],
        default="all",
    )
    parser.add_argument("--report-only", action="store_true", help="Print paper-reported values")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--output-dir", default="outputs/experiments")
    parser.add_argument("--train", default="data/narratives/train.jsonl")
    parser.add_argument("--dev", default="data/narratives/dev.jsonl")
    parser.add_argument("--test", default="data/narratives/test.jsonl")
    args = parser.parse_args()

    registry = load_experiment_config(Path(args.config_dir) / "experiments.yaml")

    if args.experiment == "list":
        print("Available experiments:")
        for exp in registry.list_experiments():
            print(f"  {exp['name']:25s} {exp['table']:20s} multiseed={exp['multiseed']}")
            print(f"    {exp['description']}")
        return

    if args.experiment == "multiturn":
        results = run_multiturn_demo(args.config_dir)
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    retriever_factory = None if args.report_only else build_retriever_factory(args.config_dir)

    runner = ExperimentRunner(
        registry,
        train_path=args.train,
        dev_path=args.dev,
        test_path=args.test,
        retriever_factory=retriever_factory,
    )

    if args.experiment == "all":
        results = runner.run_all(report_only=args.report_only)
    else:
        results = runner.run_experiment(args.experiment, report_only=args.report_only)

    summary_path = runner.save_results(results, args.output_dir)
    print_report(results)
    print(f"\nResults saved to {summary_path}")


if __name__ == "__main__":
    main()
