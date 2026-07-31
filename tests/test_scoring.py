"""Tests for core scoring and filtering logic."""

import numpy as np

from narrative2issue.generation.verification import char_ngram_jaccard, embedding_similarity
from narrative2issue.retrieval.scoring import similarity_weighted_vote


def test_char_ngram_jaccard_identical():
    text = "dui mash dhore beton dey na"
    assert char_ngram_jaccard(text, text) == 1.0


def test_char_ngram_jaccard_different():
    sim = char_ngram_jaccard("hello world", "foo bar baz")
    assert sim < 0.5


def test_embedding_similarity():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert embedding_similarity(a, b) == 1.0


def test_similarity_weighted_vote():
    index = np.array([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.0, 1.0],
        [0.8, 0.2],
        [0.7, 0.3],
    ])
    labels = ["wages", "wages", "termination", "wages", "termination"]
    query = np.array([1.0, 0.0])

    ranked = similarity_weighted_vote(query, index, labels, k=5)
    assert ranked[0][0] == "wages"
    assert ranked[0][1] > 0
