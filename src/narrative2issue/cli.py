"""Command-line interface for Narrative2Issue."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Narrative2Issue: Bangla labour-law issue mapping"
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("build-corpus", help="Segment legal documents into source units")
    subparsers.add_parser("extract-taxonomy", help="Extract taxonomy via OpenAI API")
    subparsers.add_parser("generate-narratives", help="Generate synthetic narratives")
    subparsers.add_parser("build-index", help="Build retrieval index from training data")
    subparsers.add_parser("evaluate", help="Evaluate all retrieval baselines")
    subparsers.add_parser("predict", help="Route a single narrative to top-3 issues")

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1

    script_map = {
        "build-corpus": "scripts.build_corpus",
        "extract-taxonomy": "scripts.extract_taxonomy",
        "generate-narratives": "scripts.generate_narratives",
        "build-index": "scripts.build_index",
        "evaluate": "scripts.evaluate",
        "predict": "scripts.predict",
    }

    print(f"Run: python -m {script_map[args.command]}")
    print("See scripts/ for standalone entry points.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
