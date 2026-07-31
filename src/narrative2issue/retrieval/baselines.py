"""Sparse retrieval baselines: BM25 and TF-IDF + linear SVM."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class BaseRetriever(ABC):
    @abstractmethod
    def fit(self, texts: list[str], labels: list[str]) -> None: ...

    @abstractmethod
    def predict_top3(self, query: str) -> list[tuple[str, float]]: ...


class BM25Retriever(BaseRetriever):
    """BM25 baseline (Table III: 68.2% top-1)."""

    def __init__(self):
        self.texts: list[str] = []
        self.labels: list[str] = []
        self.bm25: BM25Okapi | None = None

    def fit(self, texts: list[str], labels: list[str]) -> None:
        self.texts = texts
        self.labels = labels
        tokenized = [t.split() for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def predict_top3(self, query: str) -> list[tuple[str, float]]:
        assert self.bm25 is not None
        scores = self.bm25.get_scores(query.split())
        return _aggregate_top3(scores, self.labels)


class TfidfSvmRetriever(BaseRetriever):
    """TF-IDF + linear SVM baseline (Table III: 73.6% top-1)."""

    def __init__(self, max_features: int = 50000):
        self.vectorizer = TfidfVectorizer(max_features=max_features)
        self.classifier = LinearSVC()
        self.labels_: list[str] = []
        self.classes_: np.ndarray | None = None

    def fit(self, texts: list[str], labels: list[str]) -> None:
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        self.labels_ = labels
        self.classes_ = self.classifier.classes_

    def predict_top3(self, query: str) -> list[tuple[str, float]]:
        X = self.vectorizer.transform([query])
        decision = self.classifier.decision_function(X)[0]

        if decision.ndim == 0:
            label = str(self.classifier.classes_[0])
            return [(label, float(decision))]

        pairs = sorted(
            zip(self.classifier.classes_, decision),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(str(label), float(score)) for label, score in pairs[:3]]


def _aggregate_top3(scores: np.ndarray, labels: list[str]) -> list[tuple[str, float]]:
    from collections import defaultdict

    class_scores: dict[str, float] = defaultdict(float)
    for score, label in zip(scores, labels):
        class_scores[label] += max(0.0, float(score))

    ranked = sorted(class_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:3]
