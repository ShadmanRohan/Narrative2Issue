"""OpenAI text-embedding-3-large retriever (best model, Table III)."""

from __future__ import annotations

import numpy as np

from narrative2issue.api.client import OpenAIClient
from narrative2issue.retrieval.scoring import top_k_classes


class OpenAIEmbeddingRetriever:
    """Dense retrieval using text-embedding-3-large via OpenAI API."""

    def __init__(
        self,
        client: OpenAIClient,
        k_neighbors: int = 5,
        batch_size: int = 100,
    ):
        self.client = client
        self.k_neighbors = k_neighbors
        self.batch_size = batch_size
        self.index_embeddings: np.ndarray | None = None
        self.index_labels: list[str] = []

    def fit(self, texts: list[str], labels: list[str]) -> None:
        embeddings = self.client.embed(texts, batch_size=self.batch_size)
        matrix = np.array(embeddings, dtype=np.float64)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.index_embeddings = matrix / norms
        self.index_labels = labels

    def predict_top3(self, query: str) -> list[tuple[str, float]]:
        assert self.index_embeddings is not None
        query_emb = np.array(
            self.client.embed([query], batch_size=1)[0], dtype=np.float64
        )
        norm = np.linalg.norm(query_emb)
        if norm > 0:
            query_emb = query_emb / norm

        return top_k_classes(
            query_emb,
            self.index_embeddings,
            self.index_labels,
            k_neighbors=self.k_neighbors,
            top_n=3,
        )

    def max_similarity(self, query: str) -> float:
        assert self.index_embeddings is not None
        query_emb = np.array(
            self.client.embed([query], batch_size=1)[0], dtype=np.float64
        )
        norm = np.linalg.norm(query_emb)
        if norm > 0:
            query_emb = query_emb / norm
        sims = self.index_embeddings @ query_emb
        return float(np.max(sims))
