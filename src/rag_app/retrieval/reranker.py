from __future__ import annotations

from abc import ABC, abstractmethod
from time import perf_counter

from rag_app.core.config import Settings
from rag_app.core.logging_utils import get_logger
from rag_app.core.models import RetrievalCandidate
from rag_app.retrieval.embedding_backends import (
    describe_model_cache,
    enable_hf_offline_mode,
    resolve_local_model_source,
    tokenize,
)


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: list[RetrievalCandidate], limit: int) -> list[RetrievalCandidate]:
        raise NotImplementedError


class SimpleReranker(BaseReranker):
    """Ranks retrieved chunks by lexical overlap with the query."""

    def __init__(self) -> None:
        self.logger = get_logger("rag_app.reranker")

    def rerank(self, query: str, candidates: list[RetrievalCandidate], limit: int) -> list[RetrievalCandidate]:
        self.logger.info("Simple reranker started | candidates=%s | limit=%s", len(candidates), limit)
        query_tokens = set(tokenize(query))
        rescored: list[RetrievalCandidate] = []
        for candidate in candidates:
            chunk_tokens = set(tokenize(candidate.chunk.text))
            overlap = len(query_tokens & chunk_tokens)
            total = len(query_tokens) or 1
            candidate.rerank_score = overlap / total
            candidate.score = 0.5 * candidate.score + 0.5 * candidate.rerank_score
            rescored.append(candidate)
        rescored.sort(key=lambda candidate: candidate.score, reverse=True)
        self.logger.info("Simple reranker finished | returned=%s", min(len(rescored), limit))
        return rescored[:limit]


class CrossEncoderReranker(BaseReranker):
    def __init__(self, model_name: str, local_files_only: bool = False) -> None:
        from sentence_transformers import CrossEncoder

        self.logger = get_logger("rag_app.reranker")
        self.model_name = model_name
        started = perf_counter()
        if local_files_only:
            enable_hf_offline_mode()
        model_source = resolve_local_model_source(model_name) if local_files_only else model_name
        cache_status = describe_model_cache(model_name)
        self.logger.info(
            "Cross-encoder load started | model=%s | source=%s | local_files_only=%s | cache_status=%s | cache_path=%s | hf_home=%s",
            model_name,
            model_source,
            local_files_only,
            cache_status["status"],
            cache_status["path"],
            cache_status["hf_home"],
        )
        self.model = CrossEncoder(model_source, local_files_only=local_files_only)
        self.logger.info(
            "Cross-encoder reranker loaded | model=%s | elapsed=%.2fs",
            model_name,
            perf_counter() - started,
        )

    def rerank(self, query: str, candidates: list[RetrievalCandidate], limit: int) -> list[RetrievalCandidate]:
        if not candidates:
            return []

        self.logger.info("Cross-encoder reranker started | candidates=%s | limit=%s", len(candidates), limit)
        pairs = [(query, candidate.chunk.text) for candidate in candidates]
        scores = self.model.predict(pairs)
        rescored: list[RetrievalCandidate] = []
        for candidate, rerank_score in zip(candidates, scores, strict=False):
            candidate.rerank_score = float(rerank_score)
            candidate.score = 0.5 * candidate.score + 0.5 * candidate.rerank_score
            rescored.append(candidate)
        rescored.sort(key=lambda candidate: candidate.score, reverse=True)
        self.logger.info("Cross-encoder reranker finished | returned=%s", min(len(rescored), limit))
        return rescored[:limit]


def build_reranker(settings: Settings) -> BaseReranker:
    backend = settings.reranker_backend.lower()
    logger = get_logger("rag_app.reranker")
    logger.info(
        "Reranker selection started | backend=%s | model=%s | local_files_only=%s",
        backend,
        settings.reranker_model,
        settings.local_files_only,
    )

    if backend in {"auto", "local", "cross_encoder"}:
        try:
            return CrossEncoderReranker(
                settings.reranker_model,
                local_files_only=settings.local_files_only,
            )
        except Exception:
            logger.exception("Cross-encoder reranker initialization failed")
            raise

    if backend == "simple":
        logger.info("Using explicit SimpleReranker backend")
        return SimpleReranker()

    raise ValueError(
        "Unsupported RERANKER_BACKEND value: "
        f"{settings.reranker_backend}. Supported values: auto, local, cross_encoder, simple."
    )
