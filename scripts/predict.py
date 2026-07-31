#!/usr/bin/env python3
"""Route a single narrative to top-3 labour-law issues."""

from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

from narrative2issue.inference import IssueMapper


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Predict issue mapping for a narrative")
    parser.add_argument("--text", help="Narrative text")
    parser.add_argument("--file", help="Path to text file")
    parser.add_argument(
        "--model",
        default="text_embedding_3_large",
        choices=["labse", "me5_large_instruct", "bge_m3", "text_embedding_3_large"],
    )
    args = parser.parse_args()

    if args.file:
        text = open(args.file, encoding="utf-8").read().strip()
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read().strip()

    if not text:
        print("Provide --text, --file, or stdin input.")
        return

    try:
        mapper = IssueMapper.from_config(model_key=args.model)
    except FileNotFoundError as e:
        print(e)
        print("Cannot run prediction without training data. See data/README.md.")
        return

    result = mapper.map_narrative(text)
    print(json.dumps(
        {
            "decision": result.decision,
            "top3": result.top3,
            "max_similarity": round(result.max_similarity, 4),
            "margin": round(result.margin, 4),
            "abstain_reason": result.abstain_reason,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
