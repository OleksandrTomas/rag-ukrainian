from __future__ import annotations

from datetime import datetime, UTC
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class SourceDocument(BaseModel):
    source_id: str
    title: str
    text: str
    source_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkMetadata(BaseModel):
    source_id: str
    title: str
    chunk_id: str
    source_path: str | None = None
    page: int | None = None
    created_at: datetime = Field(default_factory=utc_now)
    extra: dict[str, Any] = Field(default_factory=dict)


class TextChunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class IndexedChunk(BaseModel):
    chunk: TextChunk
    dense_vector: list[float]
    sparse_vector: dict[str, float]


class RetrievalCandidate(BaseModel):
    chunk: TextChunk
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float = 0.0


class RetrievalLatency(BaseModel):
    embedding_seconds: float = 0.0
    search_seconds: float = 0.0
    reranking_seconds: float = 0.0
    total_seconds: float = 0.0


class QueryLatency(BaseModel):
    retrieval: RetrievalLatency
    generation_seconds: float = 0.0
    total_seconds: float = 0.0


class RetrievalResponse(BaseModel):
    candidates: list[RetrievalCandidate]
    latency: RetrievalLatency


class QueryResult(BaseModel):
    answer: str
    sources: list[ChunkMetadata]
    candidates: list[RetrievalCandidate]
    latency: QueryLatency


class IndexFailure(BaseModel):
    path: str
    error: str


class DirectoryIndexResult(BaseModel):
    source_dir: str
    total_files: int
    indexed_files: int
    indexed_chunks: int
    skipped_files: int = 0
    failed_files: int
    failures: list[IndexFailure] = Field(default_factory=list)


class DirectoryPrecheckResult(BaseModel):
    source_dir: str
    total_files: int
    ready_to_index: int
    already_indexed: int
    changed_files: int
