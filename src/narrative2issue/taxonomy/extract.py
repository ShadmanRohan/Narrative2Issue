"""LLM-assisted taxonomy extraction from legal source units."""

from __future__ import annotations

from typing import Any

from narrative2issue.api.client import OpenAIClient


def extract_taxonomy_proposals(
    client: OpenAIClient,
    source_units: list[dict[str, Any]],
    prompts: dict[str, str],
    num_runs: int = 3,
    temperature: float = 0.2,
) -> list[tuple[str, dict[str, Any]]]:
    """
    Run three independent GPT-4.1 mini proposals (Section III-A).
    Each run receives retrieved source units and proposes categories.
    """
    formatted_units = _format_source_units(source_units)
    proposals: list[tuple[str, dict[str, Any]]] = []

    for run_idx in range(num_runs):
        content, provenance = client.propose_taxonomy(
            source_units=formatted_units,
            system_prompt=prompts["system"],
            user_template=prompts["user_template"],
            temperature=temperature,
        )
        provenance["run_index"] = run_idx
        proposals.append((content, provenance))

    return proposals


def critique_proposals(
    client: OpenAIClient,
    proposals: list[str],
    critique_system_prompt: str,
    temperature: float = 0.2,
) -> tuple[str, dict[str, Any]]:
    """Separate critique pass identifies unsupported categories and overlaps."""
    combined = "\n\n---\n\n".join(proposals)
    return client.critique_taxonomy(combined, critique_system_prompt, temperature)


def _format_source_units(units: list[dict[str, Any]]) -> str:
    lines = []
    for unit in units:
        header = f"[{unit.get('id', '')}] {unit.get('section_or_rule', '')} — {unit.get('title', '')}"
        lines.append(f"{header}\n{unit.get('text', '')}")
    return "\n\n".join(lines)
