"""Local dense retrievers via sentence-transformers (LaBSE, mE5, BGE-M3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from narrative2issue.retrieval.scoring import top_k_classes


class DenseRetriever:
    """
    kNN retrieval with L2-normalized embeddings.
    Supports LaBSE, multilingual-E5-large-instruct, and BGE-M3.
    """

    def __init__(
        self,
        model_id: str,
        *,
        query_prefix: str = "",
        passage_prefix: str = "",
        device: str = "cpu",
        batch_size: int = 32,
        k_neighbors: int = 5,
    ):
        self.model_id = model_id
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.device = device
        self.batch_size = batch_size
        self.k_neighbors = k_neighbors
        self.model = None
        self.index_embeddings: np.ndarray | None = None
        self.index_labels: list[str] = []

    def _load_model(self) -> None:
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_id, device=self.device)

    def _encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        self._load_model()
        prefix = self.query_prefix if is_query else self.passage_prefix
        prefixed = [f"{prefix}{t}" for t in texts]
        embeddings = self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.array(embeddings)

    def fit(self, texts: list[str], labels: list[str]) -> None:
        self.index_labels = labels
        self.index_embeddings = self._encode(texts, is_query=False)

    def predict_top3(self, query: str) -> list[tuple[str, float]]:
        assert self.index_embeddings is not None
        query_emb = self._encode([query], is_query=True)[0]
        return top_k_classes(
            query_emb,
            self.index_embeddings,
            self.index_labels,
            k_neighbors=self.k_neighbors,
            top_n=3,
        )

    def max_similarity(self, query: str) -> float:
        """Maximum cosine similarity to indexed examples (for router abstention)."""
        assert self.index_embeddings is not None
        query_emb = self._encode([query], is_query=True)[0]
        sims = self.index_embeddings @ query_emb
        return float(np.max(sims))


def build_dense_retriever(model_key: str, config: dict[str, Any]) -> DenseRetriever:
    """Factory for local dense models from configs/models.yaml."""
    models = {
        "labse": {
            "model_id": "sentence-transformers/LaBSE",
            "device": "cpu",
        },
        "me5_large_instruct": {
            "model_id": "intfloat/multilingual-e5-large-instruct",
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "device": "cpu",
        },
        "bge_m3": {
            "model_id": "BAAI/bge-m3",
            "device": "cuda",
            "batch_size": 16,
        },
    }
    spec = models.get(model_key, config.get(model_key, {}))
    return DenseRetriever(**spec)
