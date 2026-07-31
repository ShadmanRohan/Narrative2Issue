#!/usr/bin/env python3
"""Segment official legal documents into 542 source units."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from narrative2issue.corpus.legal_sources import segment_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Build legal source corpus")
    parser.add_argument("--raw-dir", default="data/legal_sources/raw")
    parser.add_argument("--manifest", default="data/legal_sources/manifest.json")
    parser.add_argument("--output", default="data/legal_sources/source_units.jsonl")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}")
        print("Create manifest.json listing downloaded documents. See data/README.md.")
        return

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    units = segment_documents(args.raw_dir, args.output, manifest)
    print(f"Wrote {len(units)} source units to {args.output}")


if __name__ == "__main__":
    main()
