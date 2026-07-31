#!/usr/bin/env python3
"""Build retrieval index from training narratives."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from narrative2issue.generation.narratives import load_narratives
from narrative2issue.retrieval.baselines import BM25Retriever, TfidfSvmRetriever
from narrative2issue.retrieval.dense import build_dense_retriever
from narrative2issue.retrieval.openai_embeddings import OpenAIEmbeddingRetriever
from narrative2issue.utils.config import load_config


MODEL_BUILDERS = {
    "bm25": lambda _: BM25Retriever(),
    "tfidf_svm": lambda _: TfidfSvmRetriever(),
    "labse": lambda cfg: build_dense_retriever("labse", cfg),
    "me5_large_instruct": lambda cfg: build_dense_retriever("me5_large_instruct", cfg),
    "bge_m3": lambda cfg: build_dense_retriever("bge_m3", cfg),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build retrieval index")
    parser.add_argument(
        "--model",
        choices=list(MODEL_BUILDERS) + ["text_embedding_3_large"],
        default="text_embedding_3_large",
    )
    parser.add_argument("--train", default="data/narratives/train.jsonl")
    parser.add_argument("--output-dir", default="data/indices")
    parser.add_argument("--config-dir", default="configs")
    args = parser.parse_args()

    narratives = load_narratives(args.train)
    if not narratives:
        print(f"No training data at {args.train}. See data/README.md.")
        return

    texts = [n.text for n in narratives]
    labels = [n.label for n in narratives]
    config = load_config(args.config_dir)

    if args.model == "text_embedding_3_large":
        from dotenv import load_dotenv

        load_dotenv()
        from narrative2issue.api.client import get_openai_client

        retriever = OpenAIEmbeddingRetriever(get_openai_client())
    else:
        retriever = MODEL_BUILDERS[args.model](config["models"])

    retriever.fit(texts, labels)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.model}.pkl"
    with open(output_path, "wb") as f:
        pickle.dump(retriever, f)

    meta = {"model": args.model, "num_examples": len(texts), "num_classes": len(set(labels))}
    with open(output_dir / f"{args.model}_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Index saved: {output_path} ({len(texts)} examples)")


if __name__ == "__main__":
    main()
