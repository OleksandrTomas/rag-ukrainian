import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(slots=True)
class Settings:
    app_name: str
    environment: str
    openai_api_key: str | None
    openai_model: str
    embedding_backend: str
    local_embedding_model: str
    local_files_only: bool
    reranker_backend: str
    reranker_model: str
    qdrant_url: str
    qdrant_collection: str
    use_qdrant: bool
    qdrant_api_key: str | None
    preload_models: bool
    chunk_size: int
    chunk_overlap: int
    retrieval_candidates: int
    rerank_top_n: int
    dense_vector_size: int
    base_dir: Path
    raw_data_dir: Path
    processed_data_dir: Path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    base_dir = Path(__file__).resolve().parents[3]
    _load_dotenv(base_dir / ".env")

    settings = Settings(
        app_name=os.getenv("APP_NAME", "Ukrainian RAG Pipeline"),
        environment=os.getenv("ENVIRONMENT", "development"),
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "auto"),
        local_embedding_model=os.getenv("LOCAL_EMBEDDING_MODEL", "intfloat/multilingual-e5-large"),
        local_files_only=_env_bool("LOCAL_FILES_ONLY", False),
        reranker_backend=os.getenv("RERANKER_BACKEND", "auto"),
        reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "rag_knowledge_base"),
        use_qdrant=_env_bool("USE_QDRANT", False),
        qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
        preload_models=_env_bool("PRELOAD_MODELS", True),
        chunk_size=_env_int("CHUNK_SIZE", 700),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 100),
        retrieval_candidates=_env_int("RETRIEVAL_CANDIDATES", 8),
        rerank_top_n=_env_int("RERANK_TOP_N", 4),
        dense_vector_size=_env_int("DENSE_VECTOR_SIZE", 256),
        base_dir=base_dir,
        raw_data_dir=base_dir / "data" / "raw",
        processed_data_dir=base_dir / "data" / "processed",
    )
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_data_dir.mkdir(parents=True, exist_ok=True)
    return settings
