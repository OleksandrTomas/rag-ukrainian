from __future__ import annotations

from time import perf_counter

from rag_app.core.logging_utils import get_logger
from rag_app.core.models import RetrievalLatency, RetrievalResponse
from rag_app.retrieval.embedding_backends import DenseEmbedder, SparseVectorizer
from rag_app.retrieval.reranker import BaseReranker
from rag_app.retrieval.vector_store import VectorStore


class RetrievalService:
    def __init__(
        self,
        dense_embedder: DenseEmbedder,
        sparse_vectorizer: SparseVectorizer,
        vector_store: VectorStore,
        reranker: BaseReranker,
        retrieval_limit: int,
        rerank_limit: int,
    ) -> None:
        self.logger = get_logger("rag_app.retrieval_service")
        self.dense_embedder = dense_embedder
        self.sparse_vectorizer = sparse_vectorizer
        self.vector_store = vector_store
        self.reranker = reranker
        self.retrieval_limit = retrieval_limit
        self.rerank_limit = rerank_limit

    def retrieve(self, question: str) -> RetrievalResponse:
        self.logger.info("Retrieve started | chars=%s", len(question))
        total_started = perf_counter()

        stage_started = perf_counter()
        dense_query = self.dense_embedder.embed(question)
        sparse_query = self.sparse_vectorizer.vectorize(question)
        embedding_elapsed = perf_counter() - stage_started
        self.logger.info("Retrieve embeddings ready | elapsed=%.2fs", embedding_elapsed)

        stage_started = perf_counter()
        candidates = self.vector_store.search(
            dense_query=dense_query,
            sparse_query=sparse_query,
            limit=self.retrieval_limit,
        )
        search_elapsed = perf_counter() - stage_started
        self.logger.info(
            "Vector search finished | candidates=%s | elapsed=%.2fs",
            len(candidates),
            search_elapsed,
        )

        stage_started = perf_counter()
        reranked = self.reranker.rerank(question, candidates, self.rerank_limit)
        rerank_elapsed = perf_counter() - stage_started
        self.logger.info("Reranking finished | top_candidates=%s", len(reranked))
        return RetrievalResponse(
            candidates=reranked,
            latency=RetrievalLatency(
                embedding_seconds=embedding_elapsed,
                search_seconds=search_elapsed,
                reranking_seconds=rerank_elapsed,
                total_seconds=perf_counter() - total_started,
            ),
        )
