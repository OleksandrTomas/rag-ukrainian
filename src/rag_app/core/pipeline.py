from __future__ import annotations

from datetime import UTC, datetime
import json
import re
from pathlib import Path
from time import perf_counter

from rag_app.core.config import Settings
from rag_app.core.index_registry import IndexRegistry
from rag_app.core.logging_utils import get_logger
from rag_app.core.models import (
    ChunkMetadata,
    DirectoryPrecheckResult,
    DirectoryIndexResult,
    IndexFailure,
    IndexedChunk,
    QueryLatency,
    QueryResult,
    RetrievalCandidate,
    SourceDocument,
    TextChunk,
)
from rag_app.generation.llm import AnswerGenerator
from rag_app.ingestion.chunking import RecursiveChunker
from rag_app.ingestion.cleaner import TextCleaner
from rag_app.ingestion.loaders import DocumentLoader
from rag_app.retrieval.embedding_backends import SparseVectorizer, build_dense_embedder
from rag_app.retrieval.reranker import build_reranker
from rag_app.retrieval.service import RetrievalService
from rag_app.retrieval.vector_store import InMemoryVectorStore, QdrantVectorStore, VectorStore


class RagPipeline:
    def __init__(self, settings: Settings) -> None:
        self.logger = get_logger("rag_app.pipeline")
        self.settings = settings
        self.logger.info(
            "Pipeline component initialization started | use_qdrant=%s | embedding_backend=%s | reranker_backend=%s | preload_models=%s",
            settings.use_qdrant,
            settings.embedding_backend,
            settings.reranker_backend,
            settings.preload_models,
        )
        self.loader = DocumentLoader()
        self.cleaner = TextCleaner()
        self.chunker = RecursiveChunker(settings.chunk_size, settings.chunk_overlap)
        self.index_registry = IndexRegistry(settings.processed_data_dir / "index_registry.json")
        self.dense_embedder = build_dense_embedder(settings)
        self.sparse_vectorizer = SparseVectorizer()
        self.vector_store = self._build_vector_store()
        self.reranker = build_reranker(settings)
        self.retrieval_service = RetrievalService(
            dense_embedder=self.dense_embedder,
            sparse_vectorizer=self.sparse_vectorizer,
            vector_store=self.vector_store,
            reranker=self.reranker,
            retrieval_limit=self.settings.retrieval_candidates,
            rerank_limit=self.settings.rerank_top_n,
        )
        self.generator = AnswerGenerator(settings)
        self.store_backend = type(self.vector_store).__name__
        self.embedding_backend = type(self.dense_embedder).__name__
        self.reranker_backend = type(self.reranker).__name__
        self.warmup_completed = False
        self.logger.info(
            "Pipeline initialized | vector_store=%s | embedding_backend=%s | reranker=%s | vector_dim=%s",
            self.store_backend,
            self.embedding_backend,
            self.reranker_backend,
            self.dense_embedder.dimensions,
        )

    def warmup(self) -> None:
        if self.warmup_completed:
            self.logger.info("Pipeline warmup skipped | already_completed=true")
            return

        started = perf_counter()
        self.logger.info(
            "Pipeline warmup started | embedding_backend=%s | reranker=%s",
            self.embedding_backend,
            self.reranker_backend,
        )

        self.dense_embedder.embed("warmup query")
        dummy_chunk = TextChunk(
            chunk_id="warmup",
            text="warmup chunk",
            metadata=ChunkMetadata(source_id="warmup", title="warmup", chunk_id="warmup"),
        )
        self.reranker.rerank(
            "warmup query",
            [RetrievalCandidate(chunk=dummy_chunk, score=1.0, dense_score=1.0, sparse_score=0.0)],
            1,
        )
        self.warmup_completed = True
        self.logger.info("Pipeline warmup completed | elapsed=%.2fs", perf_counter() - started)

    def index_text(self, title: str, text: str, source_path: str | None = None) -> int:
        document = self.loader.load_text(title=title, text=text, source_path=source_path)
        count, _ = self._index_document(document)
        return count

    def index_file(self, path: str | Path) -> int:
        file_path = Path(path).resolve()
        status = self.index_registry.get_status(file_path)
        if status["indexed"]:
            self.logger.info("Skipping already indexed file | path=%s", file_path)
            return 0

        document = self.loader.load_path(file_path)
        count, artifact_dir = self._index_document(document)
        self.index_registry.mark_indexed(
            file_path,
            source_id=document.source_id,
            chunk_count=count,
            artifact_dir=artifact_dir,
            title=document.title,
            indexed_at=datetime.now(UTC).isoformat(),
        )
        return count

    def index_bytes(self, filename: str, content: bytes) -> int:
        document = self.loader.load_bytes(filename=filename, content=content)
        count, _ = self._index_document(document)
        return count

    def is_file_indexed(self, path: str | Path) -> bool:
        return self.index_registry.is_indexed(path)

    def get_file_index_status(self, path: str | Path) -> dict[str, object]:
        return self.index_registry.get_status(path)

    def precheck_directory(self, directory: str | Path | None = None, recursive: bool = False) -> DirectoryPrecheckResult:
        source_dir = Path(directory).resolve() if directory else self.settings.raw_data_dir
        if not source_dir.exists():
            raise ValueError(f"Directory does not exist: {source_dir}")
        if not source_dir.is_dir():
            raise ValueError(f"Path is not a directory: {source_dir}")

        files = self._collect_supported_files(source_dir, recursive=recursive)
        ready_to_index = 0
        already_indexed = 0
        changed_files = 0

        for file_path in files:
            status = self.get_file_index_status(file_path)
            reason = str(status.get("reason", ""))
            if status["indexed"]:
                already_indexed += 1
            elif reason == "content_changed":
                changed_files += 1
            else:
                ready_to_index += 1

        result = DirectoryPrecheckResult(
            source_dir=str(source_dir),
            total_files=len(files),
            ready_to_index=ready_to_index,
            already_indexed=already_indexed,
            changed_files=changed_files,
        )
        self.logger.info(
            "Directory precheck finished | total_files=%s | ready_to_index=%s | already_indexed=%s | changed_files=%s",
            result.total_files,
            result.ready_to_index,
            result.already_indexed,
            result.changed_files,
        )
        return result

    def index_directory(self, directory: str | Path | None = None, recursive: bool = False) -> DirectoryIndexResult:
        source_dir = Path(directory).resolve() if directory else self.settings.raw_data_dir
        if not source_dir.exists():
            raise ValueError(f"Directory does not exist: {source_dir}")
        if not source_dir.is_dir():
            raise ValueError(f"Path is not a directory: {source_dir}")

        files = self._collect_supported_files(source_dir, recursive=recursive)
        self.logger.info(
            "Directory indexing started | source_dir=%s | recursive=%s | files=%s",
            source_dir,
            recursive,
            len(files),
        )

        indexed_files = 0
        indexed_chunks = 0
        skipped_files = 0
        failures: list[IndexFailure] = []

        for file_path in files:
            try:
                chunk_count = self.index_file(file_path)
                if chunk_count == 0:
                    skipped_files += 1
                    self.logger.info("Directory indexing file skipped | path=%s", file_path)
                else:
                    indexed_files += 1
                    indexed_chunks += chunk_count
                    self.logger.info("Directory indexing file complete | path=%s | chunks=%s", file_path, chunk_count)
            except Exception as exc:
                self.logger.exception("Directory indexing file failed | path=%s", file_path)
                failures.append(IndexFailure(path=str(file_path), error=str(exc)))

        result = DirectoryIndexResult(
            source_dir=str(source_dir),
            total_files=len(files),
            indexed_files=indexed_files,
            indexed_chunks=indexed_chunks,
            skipped_files=skipped_files,
            failed_files=len(failures),
            failures=failures,
        )
        self.logger.info(
            "Directory indexing finished | indexed_files=%s | indexed_chunks=%s | skipped_files=%s | failed_files=%s",
            result.indexed_files,
            result.indexed_chunks,
            result.skipped_files,
            result.failed_files,
        )
        return result

    def _index_document(self, document: SourceDocument) -> tuple[int, Path]:
        started = perf_counter()
        self.logger.info("Indexing document '%s'", document.title)
        clean_text = self.cleaner.clean(document.text)
        clean_document = document.model_copy(update={"text": clean_text})
        chunks = self.chunker.split(clean_document)
        artifact_dir = self._write_processed_artifacts(clean_document, chunks)
        self.logger.info("Document '%s' split into %s chunks", document.title, len(chunks))

        indexed = [
            IndexedChunk(
                chunk=chunk,
                dense_vector=self.dense_embedder.embed(chunk.text),
                sparse_vector=self.sparse_vectorizer.vectorize(chunk.text),
            )
            for chunk in chunks
        ]
        count = self.vector_store.upsert(indexed)
        self.logger.info(
            "Document '%s' indexed | chunks=%s | artifacts=%s | elapsed=%.2fs",
            document.title,
            count,
            artifact_dir,
            perf_counter() - started,
        )
        return count, artifact_dir

    def query(self, question: str) -> QueryResult:
        total_started = perf_counter()
        self.logger.info("Query started | chars=%s", len(question))
        retrieval_result = self.retrieval_service.retrieve(question)
        top_candidates = retrieval_result.candidates
        top_chunks = [candidate.chunk for candidate in top_candidates]
        stage_started = perf_counter()
        answer = self.generator.generate(question, top_chunks)
        generation_elapsed = perf_counter() - stage_started
        self.logger.info("Generation finished | elapsed=%.2fs", generation_elapsed)

        result = QueryResult(
            answer=answer,
            sources=[candidate.chunk.metadata for candidate in top_candidates],
            candidates=top_candidates,
            latency=QueryLatency(
                retrieval=retrieval_result.latency,
                generation_seconds=generation_elapsed,
                total_seconds=perf_counter() - total_started,
            ),
        )
        self.logger.info("Query completed | sources=%s | total_elapsed=%.2fs", len(result.sources), perf_counter() - total_started)
        return result

    def retrieve(self, question: str) -> list[RetrievalCandidate]:
        return self.retrieval_service.retrieve(question).candidates

    def indexed_chunks_count(self) -> int:
        return self.vector_store.count()

    def _collect_supported_files(self, base_dir: Path, recursive: bool) -> list[Path]:
        iterator = base_dir.rglob("*") if recursive else base_dir.glob("*")
        files = [path for path in iterator if path.is_file() and path.suffix.lower() in self.loader.supported_suffixes]
        files.sort()
        return files

    def _build_vector_store(self) -> VectorStore:
        if not self.settings.use_qdrant:
            return InMemoryVectorStore()

        return QdrantVectorStore(
            url=self.settings.qdrant_url,
            collection_name=self.settings.qdrant_collection,
            vector_size=self.dense_embedder.dimensions,
            stats_path=self.settings.processed_data_dir / f"{self.settings.qdrant_collection}_bm25_stats.json",
            api_key=self.settings.qdrant_api_key,
        )

    def _write_processed_artifacts(self, document: SourceDocument, chunks: list[TextChunk]) -> Path:
        artifact_dir = self.settings.processed_data_dir / self._artifact_folder_name(document)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        clean_text_path = artifact_dir / "clean_text.txt"
        clean_text_path.write_text(document.text, encoding="utf-8")

        metadata_path = artifact_dir / "document.json"
        metadata_path.write_text(document.model_dump_json(indent=2), encoding="utf-8")

        chunks_payload = [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata.model_dump(mode="json"),
            }
            for chunk in chunks
        ]
        chunks_path = artifact_dir / "chunks.json"
        chunks_path.write_text(
            json.dumps(chunks_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return artifact_dir

    @staticmethod
    def _artifact_folder_name(document: SourceDocument) -> str:
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", document.title).strip("_").lower() or "document"
        return f"{document.source_id}__{slug}"
