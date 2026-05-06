from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from rag_app.api.schemas import QueryRequest
from rag_app.core.config import Settings, get_settings
from rag_app.core.logging_utils import get_logger
from rag_app.core.pipeline import RagPipeline


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    return RagPipeline(get_settings())


logger = get_logger("rag_app.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.preload_models:
        logger.info("Application startup preload enabled")
        try:
            get_pipeline().warmup()
        except Exception:
            logger.exception("Application startup preload failed")
            raise
    else:
        logger.info("Application startup preload disabled")
    yield


app = FastAPI(title="Ukrainian RAG Pipeline", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request, call_next):
    logger.info("HTTP %s %s started", request.method, request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("HTTP %s %s failed", request.method, request.url.path)
        raise
    logger.info("HTTP %s %s completed with status %s", request.method, request.url.path, response.status_code)
    return response


@app.get("/health")
def health() -> dict[str, str]:
    pipeline = get_pipeline()
    logger.info("Health check requested")
    return {
        "status": "ok",
        "vector_store": pipeline.store_backend,
        "embedding_backend": pipeline.embedding_backend,
        "reranker_backend": pipeline.reranker_backend,
        "warmup_completed": str(pipeline.warmup_completed).lower(),
        "indexed_chunks": str(pipeline.indexed_chunks_count()),
    }


@app.post("/chat/query")
def chat_query(payload: QueryRequest):
    logger.info("Chat query received, length=%s", len(payload.question))
    result = get_pipeline().query(payload.question)
    logger.info("Chat query completed with %s sources", len(result.sources))
    return result.model_dump(mode="json")


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    settings: Settings = get_settings()
    html_path = settings.base_dir / "src" / "rag_app" / "ui" / "index.html"
    return HTMLResponse(
        content=html_path.read_text(encoding="utf-8"),
        media_type="text/html; charset=utf-8",
    )
