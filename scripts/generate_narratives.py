#!/usr/bin/env python3
"""Generate synthetic training/dev/test narratives (Section III-B)."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from narrative2issue.api.client import get_openai_client
from narrative2issue.generation.narratives import generate_class_narratives, save_narratives
from narrative2issue.generation.verification import filter_narratives
from narrative2issue.taxonomy.merge import load_taxonomy
from narrative2issue.utils.config import load_config


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate synthetic narratives")
    parser.add_argument("--taxonomy", default="data/taxonomy/issue_taxonomy.json")
    parser.add_argument("--partition", choices=["train", "dev", "test"], default="train")
    parser.add_argument("--output", default="data/narratives/train.jsonl")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--dry-run", action="store_true", help="List classes without API calls")
    args = parser.parse_args()

    config = load_config(args.config_dir)
    taxonomy = load_taxonomy(args.taxonomy)
    gen_cfg = config["default"]["generation"]

    if args.dry_run:
        for cls in taxonomy["classes"]:
            print(f"  Would generate 300 narratives for: {cls['id']}")
        return

    client = get_openai_client()
    all_records = []

    for cls in taxonomy["classes"]:
        records = list(
            generate_class_narratives(
                client,
                cls,
                partition=args.partition,
                num_base=gen_cfg["base_situations"],
                num_variants=gen_cfg["controlled_variants"],
                num_hard=gen_cfg["hard_negatives"],
                registers=gen_cfg["registers"],
            )
        )
        accepted, rejected = filter_narratives(
            records,
            jaccard_max=gen_cfg["filtering"]["char_5gram_jaccard_max"],
            embedding_max=gen_cfg["filtering"]["embedding_similarity_max"],
            embed_fn=lambda texts: client.embed(texts),
        )
        print(f"{cls['id']}: {len(accepted)} accepted, {len(rejected)} rejected")
        all_records.extend(accepted)

    save_narratives(all_records, args.output)
    print(f"Wrote {len(all_records)} narratives to {args.output}")


if __name__ == "__main__":
    main()
