#!/usr/bin/env python3
"""Evaluate all six retrieval baselines (Table III)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from narrative2issue.api.client import get_openai_client
from narrative2issue.evaluation.bootstrap import stratified_bootstrap_ci
from narrative2issue.evaluation.metrics import compute_all_metrics, top1_accuracy
from narrative2issue.generation.narratives import load_narratives
from narrative2issue.retrieval.baselines import BM25Retriever, TfidfSvmRetriever
from narrative2issue.retrieval.dense import build_dense_retriever
from narrative2issue.retrieval.openai_embeddings import OpenAIEmbeddingRetriever
from narrative2issue.utils.config import load_config


def evaluate_retriever(retriever, test_records):
    top1_preds, top3_preds, labels, in_scope, scores = [], [], [], [], []

    for record in test_records:
        top3 = retriever.predict_top3(record.text)
        top3_labels = [t[0] for t in top3]
        top3_preds.append(top3_labels)
        scores.append(retriever.max_similarity(record.text) if hasattr(retriever, "max_similarity") else top3[0][1])

        if record.in_scope:
            top1_preds.append(top3_labels[0] if top3_labels else "")
            labels.append(record.label)
        in_scope.append(record.in_scope)

    in_scope_top1 = [p for p, ins in zip(top1_preds, in_scope) if ins]
    in_scope_labels = [y for y, ins in zip(labels, in_scope) if ins]
    in_scope_top3 = [p for p, ins in zip(top3_preds, in_scope) if ins]

    metrics = compute_all_metrics(
        top1_preds=in_scope_top1,
        top3_preds=in_scope_top3,
        labels=in_scope_labels,
        in_scope_flags=in_scope,
        confidence_scores=scores,
    )

    if in_scope_labels:
        _, ci_low, ci_high = stratified_bootstrap_ci(
            in_scope_labels,
            in_scope_top1,
            metric_fn=top1_accuracy,
            n_samples=10000,
        )
        metrics["top1_ci_lower"] = ci_low
        metrics["top1_ci_upper"] = ci_high

    return metrics


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate retrieval baselines")
    parser.add_argument("--train", default="data/narratives/train.jsonl")
    parser.add_argument("--test", default="data/narratives/test.jsonl")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["bm25", "tfidf_svm", "labse", "me5_large_instruct", "bge_m3", "text_embedding_3_large"],
    )
    parser.add_argument("--output", default="outputs/evaluation_results.json")
    parser.add_argument("--config-dir", default="configs")
    args = parser.parse_args()

    train = load_narratives(args.train)
    test = load_narratives(args.test)

    if not train or not test:
        print("Train or test data not found. See data/README.md.")
        reported = load_config(args.config_dir)["models"].get("reported_results", {})
        print("\nPaper-reported results (Table III):")
        for model, metrics in reported.items():
            print(f"  {model}: {metrics}")
        return

    texts = [n.text for n in train]
    labels = [n.label for n in train]
    config = load_config(args.config_dir)
    results = {}

    builders = {
        "bm25": lambda: BM25Retriever(),
        "tfidf_svm": lambda: TfidfSvmRetriever(),
        "labse": lambda: build_dense_retriever("labse", config["models"]),
        "me5_large_instruct": lambda: build_dense_retriever("me5_large_instruct", config["models"]),
        "bge_m3": lambda: build_dense_retriever("bge_m3", config["models"]),
        "text_embedding_3_large": lambda: OpenAIEmbeddingRetriever(get_openai_client()),
    }

    for model_key in args.models:
        print(f"Evaluating {model_key}...")
        retriever = builders[model_key]()
        retriever.fit(texts, labels)
        results[model_key] = evaluate_retriever(retriever, test)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults written to {output}")
    for model, metrics in results.items():
        print(
            f"  {model}: top1={metrics['top1_accuracy']:.1%}, "
            f"hit3={metrics['hit_at_3']:.1%}, "
            f"macro_f1={metrics['macro_f1']:.1%}, "
            f"oos_auc={metrics['oos_auroc']:.1%}"
        )


if __name__ == "__main__":
    main()
