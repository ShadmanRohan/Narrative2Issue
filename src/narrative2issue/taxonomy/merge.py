"""Source-grounded taxonomy merging (27 candidates → 11 classes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_taxonomy(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_class_ids(taxonomy: dict[str, Any]) -> list[str]:
    return [cls["id"] for cls in taxonomy["classes"]]


def merge_taxonomy_proposals(
    proposals: list[str],
    critique: str,
    source_unit_ids: set[str],
) -> dict[str, Any]:
    """
    Merge independent proposals after critique.
    Categories without retrievable anchors are rejected (Section III-A).
    """
    merged_classes: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for proposal_text in proposals:
        for candidate in _parse_categories(proposal_text):
            anchor_ids = set(candidate.get("statutory_anchors", []))
            if not anchor_ids.intersection(source_unit_ids):
                continue

            class_id = candidate.get("id") or _slugify(candidate.get("label", ""))
            if class_id in seen_ids:
                continue

            seen_ids.add(class_id)
            merged_classes.append(
                {
                    "id": class_id,
                    "label": candidate.get("label", class_id),
                    "description": candidate.get("description", ""),
                    "inclusion_rules": candidate.get("inclusion_rules", []),
                    "exclusion_rules": candidate.get("exclusion_rules", []),
                    "statutory_anchors": list(anchor_ids),
                    "neighbours": candidate.get("neighbours", []),
                    "example_situations": candidate.get("example_situations", []),
                }
            )

    return {
        "version": "generated",
        "num_classes": len(merged_classes),
        "classes": merged_classes,
        "critique_summary": critique[:500] if critique else "",
    }


def _parse_categories(proposal_text: str) -> list[dict[str, Any]]:
    """Parse structured or JSON-like category proposals from LLM output."""
    try:
        data = json.loads(proposal_text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "categories" in data:
            return data["categories"]
    except json.JSONDecodeError:
        pass
    return []


def _slugify(label: str) -> str:
    return label.lower().replace("/", "_").replace(" ", "_").replace("-", "_")
