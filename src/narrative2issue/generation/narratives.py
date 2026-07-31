"""Synthetic narrative generation with register balancing (Section III-B)."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from narrative2issue.api.client import OpenAIClient


REGISTERS = [
    "standard_bangla",
    "romanized_bangla",
    "code_mixed",
    "english",
    "noisy_bangla",
]

VARIANT_TYPES = ["base_situation", "controlled_variant", "hard_negative"]


@dataclass
class NarrativeRecord:
    id: str
    text: str
    label: str
    register: str
    partition: str
    in_scope: bool
    scenario_id: str
    source_unit_ids: list[str] = field(default_factory=list)
    variant_type: str = "base_situation"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_narratives(path: str | Path) -> list[NarrativeRecord]:
    path = Path(path)
    if not path.exists():
        return []

    records: list[NarrativeRecord] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            records.append(NarrativeRecord(**data))
    return records


def save_narratives(records: list[NarrativeRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def generate_class_narratives(
    client: OpenAIClient,
    issue_class: dict[str, Any],
    *,
    partition: str = "train",
    num_base: int = 30,
    num_variants: int = 240,
    num_hard: int = 30,
    registers: list[str] | None = None,
) -> Iterator[NarrativeRecord]:
    """
    Generate 300 narratives per class:
    30 base + 240 controlled variants + 30 contrastive hard negatives.
    """
    registers = registers or REGISTERS
    class_id = issue_class["id"]
    neighbours = issue_class.get("neighbours", [])

    for i in range(num_base):
        register = registers[i % len(registers)]
        yield _build_record(
            client,
            class_id=class_id,
            register=register,
            variant_type="base_situation",
            partition=partition,
            scenario_suffix=f"BASE-{i:03d}",
            target_neighbour=None,
        )

    for i in range(num_variants):
        register = registers[i % len(registers)]
        yield _build_record(
            client,
            class_id=class_id,
            register=register,
            variant_type="controlled_variant",
            partition=partition,
            scenario_suffix=f"VAR-{i:03d}",
            target_neighbour=None,
        )

    for i in range(num_hard):
        register = registers[i % len(registers)]
        neighbour = neighbours[i % len(neighbours)] if neighbours else None
        yield _build_record(
            client,
            class_id=class_id,
            register=register,
            variant_type="hard_negative",
            partition=partition,
            scenario_suffix=f"HARD-{i:03d}",
            target_neighbour=neighbour,
        )


def _build_record(
    client: OpenAIClient,
    *,
    class_id: str,
    register: str,
    variant_type: str,
    partition: str,
    scenario_suffix: str,
    target_neighbour: str | None,
) -> NarrativeRecord:
    prompt = _build_generation_prompt(class_id, register, variant_type, target_neighbour)
    text, provenance = client.generate_narrative(prompt, partition=partition, temperature=0.7)
    scenario_id = f"{class_id.upper()}-{scenario_suffix}-{uuid.uuid4().hex[:6]}"

    return NarrativeRecord(
        id=str(uuid.uuid4()),
        text=text.strip(),
        label=class_id,
        register=register,
        partition=partition,
        in_scope=True,
        scenario_id=scenario_id,
        variant_type=variant_type,
        metadata={"provenance": provenance, "target_neighbour": target_neighbour},
    )


def _build_generation_prompt(
    class_id: str,
    register: str,
    variant_type: str,
    target_neighbour: str | None,
) -> str:
    parts = [
        f"Issue class: {class_id}",
        f"Register: {register}",
        f"Variant: {variant_type}",
        "Do not name the legal category; describe events in everyday language.",
    ]
    if target_neighbour:
        parts.append(f"Hard negative target neighbour: {target_neighbour}")
    return "\n".join(parts)
