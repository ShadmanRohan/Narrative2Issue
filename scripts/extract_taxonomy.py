#!/usr/bin/env python3
"""Extract taxonomy via multi-turn pipeline (Section III-A)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from narrative2issue.api.client import get_openai_client
from narrative2issue.corpus.legal_sources import load_source_units
from narrative2issue.experiments.multiturn import MultiturnTaxonomyPipeline
from narrative2issue.utils.config import load_config


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Multi-turn taxonomy extraction")
    parser.add_argument("--sources", default="data/legal_sources/source_units.jsonl")
    parser.add_argument("--output", default="data/taxonomy/issue_taxonomy_generated.json")
    parser.add_argument("--turns-log", default="outputs/multiturn/taxonomy_turns.json")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--dry-run", action="store_true", help="Show multiturn structure only")
    args = parser.parse_args()

    config = load_config(args.config_dir)
    gen_cfg = config["generation"]

    if args.dry_run:
        from narrative2issue.experiments.registry import load_experiment_config

        registry = load_experiment_config()
        print("Multi-turn taxonomy pipeline (Section III-A):")
        for turn in registry.multiturn["taxonomy"]["turns"]:
            print(f"  Turn {turn['id']}: model={turn.get('model', turn.get('action', ''))}")
        print(f"\nIndependent proposal runs: {config['default']['taxonomy']['num_independent_runs']}")
        return

    units = load_source_units(args.sources)
    if not units:
        print("No source units found. Run scripts/build_corpus.py first.")
        return

    unit_dicts = [u.to_dict() for u in units]
    source_ids = {u.id for u in units}

    client = get_openai_client()
    pipeline = MultiturnTaxonomyPipeline(
        client,
        num_proposal_runs=config["default"]["taxonomy"]["num_independent_runs"],
        taxonomy_temperature=config["models"]["generation_api"]["taxonomy"]["temperature"],
    )

    result = pipeline.run(
        unit_dicts,
        prompts={
            "taxonomy_system": gen_cfg["taxonomy_prompt"]["system"],
            "taxonomy_user": gen_cfg["taxonomy_prompt"]["user_template"],
            "critique_system": gen_cfg["critique_prompt"]["system"],
        },
        source_unit_ids=source_ids,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result.final_output, f, ensure_ascii=False, indent=2)

    turns_log = Path(args.turns_log)
    turns_log.parent.mkdir(parents=True, exist_ok=True)
    with open(turns_log, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_turns": result.num_turns,
                "turns": [
                    {"turn_id": t.turn_id, "role": t.role, "provenance": t.provenance}
                    for t in result.turns
                ],
            },
            f,
            indent=2,
        )

    print(f"Multi-turn taxonomy complete: {result.num_turns} turns")
    print(f"  Merged classes: {result.final_output.get('num_classes', '?')}")
    print(f"  Taxonomy: {output}")
    print(f"  Turn log: {turns_log}")


if __name__ == "__main__":
    main()
