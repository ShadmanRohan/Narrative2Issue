"""Similarity-weighted kNN voting (Equation 1, Section III-C)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def cosine_similarity(query: np.ndarray, passages: np.ndarray) -> np.ndarray:
    """Cosine similarity with L2-normalized vectors."""
    return passages @ query


def similarity_weighted_vote(
    query_embedding: np.ndarray,
    index_embeddings: np.ndarray,
    index_labels: list[str],
    k: int = 5,
) -> list[tuple[str, float]]:
    """
    S(c|q) = sum_{i in N_k(q)} 1[yi=c] * max(0, cos(q, xi))^2

    Returns top classes sorted by score descending.
    """
    sims = cosine_similarity(query_embedding, index_embeddings)
    top_k_idx = np.argsort(sims)[::-1][:k]

    scores: dict[str, float] = defaultdict(float)
    for idx in top_k_idx:
        sim = max(0.0, float(sims[idx]))
        label = index_labels[idx]
        scores[label] += sim**2

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked


def top_k_classes(
    query_embedding: np.ndarray,
    index_embeddings: np.ndarray,
    index_labels: list[str],
    k_neighbors: int = 5,
    top_n: int = 3,
) -> list[tuple[str, float]]:
    """Return top-N issue classes from k-nearest neighbour voting."""
    ranked = similarity_weighted_vote(
        query_embedding, index_embeddings, index_labels, k=k_neighbors
    )
    return ranked[:top_n]
