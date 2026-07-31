"""Consistency and leakage filters for generated narratives (Section III-B)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from narrative2issue.generation.narratives import NarrativeRecord


def char_ngram_jaccard(text_a: str, text_b: str, n: int = 5) -> float:
    """Character 5-gram Jaccard similarity; reject if > 0.55."""
    grams_a = {text_a[i : i + n] for i in range(max(len(text_a) - n + 1, 0))}
    grams_b = {text_b[i : i + n] for i in range(max(len(text_b) - n + 1, 0))}
    if not grams_a or not grams_b:
        return 0.0
    intersection = len(grams_a & grams_b)
    union = len(grams_a | grams_b)
    return intersection / union


def embedding_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity between embedding vectors; reject if > 0.92."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def filter_narratives(
    records: list[NarrativeRecord],
    *,
    jaccard_max: float = 0.55,
    embedding_max: float = 0.92,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    verify_fn: Callable[[NarrativeRecord], bool] | None = None,
) -> tuple[list[NarrativeRecord], list[tuple[NarrativeRecord, str]]]:
    """
    Apply consistency and leakage filters.
    Returns (accepted, rejected_with_reason).
    """
    accepted: list[NarrativeRecord] = []
    rejected: list[tuple[NarrativeRecord, str]] = []

    embeddings: list[np.ndarray] = []
    if embed_fn:
        raw = embed_fn([r.text for r in records])
        embeddings = [np.array(e) for e in raw]

    for idx, record in enumerate(records):
        if verify_fn and not verify_fn(record):
            rejected.append((record, "verifier_rejected"))
            continue

        duplicate = False
        for prev_idx, prev in enumerate(accepted):
            if char_ngram_jaccard(record.text, prev.text) > jaccard_max:
                rejected.append((record, "jaccard_duplicate"))
                duplicate = True
                break

            if embeddings and embed_fn:
                sim = embedding_similarity(embeddings[idx], embeddings[prev_idx])
                if sim > embedding_max:
                    rejected.append((record, "embedding_duplicate"))
                    duplicate = True
                    break

        if not duplicate:
            accepted.append(record)

    return accepted, rejected
