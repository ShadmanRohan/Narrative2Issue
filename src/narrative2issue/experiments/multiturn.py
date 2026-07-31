"""Multi-turn LLM pipelines for taxonomy and narrative generation (Section III-A/B)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from narrative2issue.api.client import OpenAIClient
from narrative2issue.taxonomy.extract import critique_proposals, extract_taxonomy_proposals
from narrative2issue.taxonomy.merge import merge_taxonomy_proposals


@dataclass
class TurnRecord:
    turn_id: str
    role: str
    output: str
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiturnResult:
    turns: list[TurnRecord]
    final_output: Any
    num_turns: int


class MultiturnTaxonomyPipeline:
    """
    Multi-turn taxonomy construction (Section III-A, Fig. 2):
      Turn 1–3: independent GPT-4.1 mini proposal runs
      Turn 4:   critique pass (unsupported categories, overlapping boundaries)
      Turn 5:   source-grounded merge (27 candidates → 11 classes)
    """

    TURN_IDS = ["propose_run_1", "propose_run_2", "propose_run_3", "critique", "merge"]

    def __init__(
        self,
        client: OpenAIClient,
        *,
        num_proposal_runs: int = 3,
        taxonomy_temperature: float = 0.2,
    ):
        self.client = client
        self.num_proposal_runs = num_proposal_runs
        self.taxonomy_temperature = taxonomy_temperature
        self.turns: list[TurnRecord] = []

    def run(
        self,
        source_units: list[dict[str, Any]],
        prompts: dict[str, str],
        source_unit_ids: set[str],
    ) -> MultiturnResult:
        self.turns = []

        # Turns 1–3: independent proposals
        proposals = extract_taxonomy_proposals(
            self.client,
            source_units,
            prompts={
                "system": prompts["taxonomy_system"],
                "user_template": prompts["taxonomy_user"],
            },
            num_runs=self.num_proposal_runs,
            temperature=self.taxonomy_temperature,
        )
        for i, (content, prov) in enumerate(proposals):
            self.turns.append(
                TurnRecord(
                    turn_id=f"propose_run_{i + 1}",
                    role="assistant",
                    output=content,
                    provenance=prov,
                )
            )

        proposal_texts = [p[0] for p in proposals]

        # Turn 4: critique
        critique_text, critique_prov = critique_proposals(
            self.client,
            proposal_texts,
            prompts["critique_system"],
            temperature=self.taxonomy_temperature,
        )
        self.turns.append(
            TurnRecord(
                turn_id="critique",
                role="critic",
                output=critique_text,
                provenance=critique_prov,
            )
        )

        # Turn 5: grounded merge
        merged = merge_taxonomy_proposals(proposal_texts, critique_text, source_unit_ids)
        self.turns.append(
            TurnRecord(
                turn_id="merge",
                role="system",
                output=str(merged),
                provenance={"num_classes": merged.get("num_classes", 0)},
            )
        )

        return MultiturnResult(
            turns=self.turns,
            final_output=merged,
            num_turns=len(self.turns),
        )


class MultiturnNarrativePipeline:
    """
    Multi-turn narrative generation (Section III-B):
      Turn 1: generate narrative (GPT-4.1 mini for train, GPT-5 mini for test)
      Turn 2: verify agreement among facts, label, and source units (temp 0.0)
    """

    TURN_IDS = ["generate", "verify"]

    def __init__(self, client: OpenAIClient):
        self.client = client
        self.turns: list[TurnRecord] = []

    def run(
        self,
        *,
        generation_prompt: str,
        label: str,
        source_unit_ids: list[str],
        partition: str = "train",
        verification_system: str = "",
    ) -> MultiturnResult:
        self.turns = []

        # Turn 1: generate
        text, gen_prov = self.client.generate_narrative(
            generation_prompt, partition=partition, temperature=0.7
        )
        self.turns.append(
            TurnRecord(turn_id="generate", role="generator", output=text, provenance=gen_prov)
        )

        # Turn 2: verify
        verdict, ver_prov = self.client.verify_narrative(
            text, label, source_unit_ids, verification_system, temperature=0.0
        )
        accepted = "accept" in verdict.lower() and "reject" not in verdict.lower()
        ver_prov["accepted"] = accepted

        self.turns.append(
            TurnRecord(turn_id="verify", role="verifier", output=verdict, provenance=ver_prov)
        )

        return MultiturnResult(
            turns=self.turns,
            final_output={"text": text, "accepted": accepted, "label": label},
            num_turns=len(self.turns),
        )
