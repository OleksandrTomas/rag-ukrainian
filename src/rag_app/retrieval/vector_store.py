from __future__ import annotations

from abc import ABC, abstractmethod
from hashlib import sha1
from pathlib import Path
from typing import Any

from rag_app.core.models import ChunkMetadata, IndexedChunk, RetrievalCandidate, TextChunk
from rag_app.retrieval.bm25 import BM25Stats, bm25_score
from rag_app.retrieval.embedding_backends import cosine_similarity


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, items: list[IndexedChunk]) -> int:
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        dense_query: list[float],
        sparse_query: dict[str, float],
        limit: int,
    ) -> list[RetrievalCandidate]:
        raise NotImplementedError


class InMemoryVectorStore(VectorStore):
    """A simple store to validate the retrieval pipeline before full Qdrant integration."""

    def __init__(self) -> None:
        self._items: list[IndexedChunk] = []
        self._bm25_stats = BM25Stats()

    def upsert(self, items: list[IndexedChunk]) -> int:
        self._items.extend(items)
        self._bm25_stats.add_documents([item.sparse_vector for item in items])
        return len(items)

    def count(self) -> int:
        return len(self._items)

    def search(
        self,
        dense_query: list[float],
        sparse_query: dict[str, float],
        limit: int,
    ) -> list[RetrievalCandidate]:
        scored: list[RetrievalCandidate] = []
        for item in self._items:
            dense_score = cosine_similarity(dense_query, item.dense_vector)
            sparse_score = bm25_score(sparse_query, item.sparse_vector, self._bm25_stats)
            score = 0.65 * dense_score + 0.35 * sparse_score
            scored.append(
                RetrievalCandidate(
                    chunk=item.chunk,
                    score=score,
                    dense_score=dense_score,
                    sparse_score=sparse_score,
                )
            )
        scored.sort(key=lambda candidate: candidate.score, reverse=True)
        return scored[:limit]

    def get_all_chunks(self) -> list[TextChunk]:
        return [item.chunk for item in self._items]


class QdrantVectorStore(VectorStore):
    """
    Qdrant-backed store.

    Dense and sparse retrieval are both executed natively in Qdrant and fused
    on the server side through the Query API.
    """

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(
        self,
        url: str,
        collection_name: str,
        vector_size: int,
        stats_path: Path,
        api_key: str | None = None,
    ) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, SparseVectorParams, VectorParams

        self.collection_name = collection_name
        self.client = QdrantClient(url=url, api_key=api_key)
        self.vector_size = vector_size

        existing = {collection.name for collection in self.client.get_collections().collections}
        if collection_name not in existing:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    self.DENSE_VECTOR_NAME: VectorParams(size=vector_size, distance=Distance.COSINE),
                },
                sparse_vectors_config={
                    self.SPARSE_VECTOR_NAME: SparseVectorParams(),
                },
            )
        else:
            collection_info = self.client.get_collection(collection_name=collection_name)
            config_params = collection_info.config.params.vectors
            sparse_params = getattr(collection_info.config.params, "sparse_vectors", None)

            dense_config = None
            if isinstance(config_params, dict):
                dense_config = config_params.get(self.DENSE_VECTOR_NAME)
            else:
                dense_config = config_params

            existing_size = getattr(dense_config, "size", None)
            has_sparse = False
            if isinstance(sparse_params, dict):
                has_sparse = self.SPARSE_VECTOR_NAME in sparse_params

            if existing_size is not None and int(existing_size) != int(vector_size):
                raise ValueError(
                    "Qdrant collection dimension mismatch. "
                    f"Collection '{collection_name}' expects {existing_size}, "
                    f"but the current embedding backend produces {vector_size}. "
                    "Delete and recreate the collection, or use the same embedding backend "
                    "for both indexing and querying."
                )
            if not has_sparse:
                raise ValueError(
                    "Qdrant collection is missing native sparse vector configuration. "
                    "Delete and recreate the collection so it can store both dense and sparse vectors."
                )

    def upsert(self, items: list[IndexedChunk]) -> int:
        from qdrant_client.models import PointStruct

        points = []
        for item in items:
            payload = {
                "text": item.chunk.text,
                "metadata": item.chunk.metadata.model_dump(mode="json"),
            }
            points.append(
                PointStruct(
                    id=item.chunk.chunk_id,
                    vector={
                        self.DENSE_VECTOR_NAME: item.dense_vector,
                        self.SPARSE_VECTOR_NAME: self._to_qdrant_sparse_vector(item.sparse_vector),
                    },
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(items)

    def count(self) -> int:
        count_result = self.client.count(collection_name=self.collection_name, exact=True)
        return int(count_result.count)

    def search(
        self,
        dense_query: list[float],
        sparse_query: dict[str, float],
        limit: int,
    ) -> list[RetrievalCandidate]:
        from qdrant_client import models

        prefetch_limit = max(limit * 5, limit)
        prefetch = [
            models.Prefetch(
                query=dense_query,
                using=self.DENSE_VECTOR_NAME,
                limit=prefetch_limit,
            )
        ]
        sparse_vector = self._to_qdrant_sparse_vector(sparse_query)
        if sparse_vector.indices:
            prefetch.insert(
                0,
                models.Prefetch(
                    query=sparse_vector,
                    using=self.SPARSE_VECTOR_NAME,
                    limit=prefetch_limit,
                ),
            )

        result = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        points = list(result.points) if hasattr(result, "points") else list(result)

        candidates: list[RetrievalCandidate] = []
        for hit in points:
            chunk = self._chunk_from_hit(hit)
            score = float(getattr(hit, "score", 0.0) or 0.0)
            candidates.append(
                RetrievalCandidate(
                    chunk=chunk,
                    score=score,
                    dense_score=0.0,
                    sparse_score=0.0,
                )
            )
        return candidates

    @staticmethod
    def _chunk_from_hit(hit: Any) -> TextChunk:
        payload = getattr(hit, "payload", {}) or {}
        text = str(payload.get("text", ""))
        metadata_data = payload.get("metadata", {}) or {}
        metadata = ChunkMetadata.model_validate(metadata_data)
        return TextChunk(chunk_id=metadata.chunk_id, text=text, metadata=metadata)

    @classmethod
    def _to_qdrant_sparse_vector(cls, sparse_vector: dict[str, float]):
        from qdrant_client import models

        aggregated: dict[int, float] = {}
        for token, value in sparse_vector.items():
            index = cls._token_to_sparse_index(token)
            aggregated[index] = aggregated.get(index, 0.0) + float(value)

        indices = sorted(aggregated)
        values = [aggregated[index] for index in indices]
        return models.SparseVector(indices=indices, values=values)

    @staticmethod
    def _token_to_sparse_index(token: str) -> int:
        digest = sha1(token.encode("utf-8")).hexdigest()
        return int(digest[:8], 16)
