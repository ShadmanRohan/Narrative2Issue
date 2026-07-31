"""Retrieval baselines: sparse, local dense models, and OpenAI embeddings."""

from narrative2issue.retrieval.baselines import BM25Retriever, TfidfSvmRetriever
from narrative2issue.retrieval.dense import DenseRetriever, build_dense_retriever
from narrative2issue.retrieval.scoring import similarity_weighted_vote
from narrative2issue.retrieval.openai_embeddings import OpenAIEmbeddingRetriever

__all__ = [
    "BM25Retriever",
    "TfidfSvmRetriever",
    "DenseRetriever",
    "build_dense_retriever",
    "OpenAIEmbeddingRetriever",
    "similarity_weighted_vote",
]
