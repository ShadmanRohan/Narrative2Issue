"""Inference API for issue routing (deployment layer, Section V-B)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from narrative2issue.generation.narratives import load_narratives
from narrative2issue.retrieval.dense import DenseRetriever, build_dense_retriever
from narrative2issue.retrieval.openai_embeddings import OpenAIEmbeddingRetriever
from narrative2issue.router.selective import RouterConfig, SelectiveRouter
from narrative2issue.utils.config import load_config


@dataclass
class IssueMappingResult:
    decision: str
    top3: list[dict[str, Any]]
    max_similarity: float
    margin: float
    abstain_reason: str = ""


class IssueMapper:
    """
    End-to-end issue mapper: retrieval + selective abstention.
    Separates routing from statutory retrieval and explanation (Section V-B).
    """

    def __init__(
        self,
        retriever: Any,
        router: SelectiveRouter | None = None,
    ):
        self.retriever = retriever
        self.router = router or SelectiveRouter(RouterConfig(tau=0.65, delta=0.02))

    @classmethod
    def from_config(
        cls,
        model_key: str = "text_embedding_3_large",
        train_path: str = "data/narratives/train.jsonl",
        config_dir: str = "configs",
    ) -> "IssueMapper":
        config = load_config(config_dir)
        narratives = load_narratives(train_path)

        if not narratives:
            raise FileNotFoundError(
                f"No training narratives at {train_path}. "
                "See data/README.md — full corpus will be added later."
            )

        texts = [n.text for n in narratives]
        labels = [n.label for n in narratives]

        if model_key == "text_embedding_3_large":
            from narrative2issue.api.client import get_openai_client

            client = get_openai_client()
            retriever = OpenAIEmbeddingRetriever(client)
        else:
            retriever = build_dense_retriever(model_key, config["models"])

        retriever.fit(texts, labels)
        return cls(retriever)

    def map_narrative(self, text: str) -> IssueMappingResult:
        top3 = self.retriever.predict_top3(text)
        max_sim = self.retriever.max_similarity(text)
        routed = self.router.route(top3, max_sim)

        return IssueMappingResult(
            decision=routed.decision,
            top3=[{"issue": issue, "score": score} for issue, score in routed.top3],
            max_similarity=routed.max_similarity,
            margin=routed.margin,
            abstain_reason=routed.reason if routed.decision == "abstain" else "",
        )
