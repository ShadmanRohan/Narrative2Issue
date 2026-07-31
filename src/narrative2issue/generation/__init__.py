"""Synthetic narrative generation and verification."""

from narrative2issue.generation.narratives import (
    NarrativeRecord,
    generate_class_narratives,
    load_narratives,
)
from narrative2issue.generation.verification import (
    char_ngram_jaccard,
    filter_narratives,
    embedding_similarity,
)

__all__ = [
    "NarrativeRecord",
    "generate_class_narratives",
    "load_narratives",
    "char_ngram_jaccard",
    "filter_narratives",
    "embedding_similarity",
]
