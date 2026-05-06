from __future__ import annotations

import math
import os
import re
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from rag_app.core.config import Settings
from rag_app.core.logging_utils import get_logger


TOKEN_PATTERN = re.compile(r"[A-Za-z\u0400-\u04FF0-9_']+")
LOGGER = get_logger("rag_app.embeddings")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def normalize_token(token: str) -> str:
    return token.lower().replace("’", "'").replace("`", "'").strip("'")


@lru_cache(maxsize=1)
def _get_simplemma_lemmatizer():
    try:
        from simplemma import lemmatize
    except Exception as exc:
        LOGGER.exception("Sparse lemmatizer initialization failed | missing_dependency=simplemma")
        raise ImportError(
            "Sparse BM25 lemmatization requires the 'simplemma' package. "
            "Install project dependencies before indexing or querying."
        ) from exc
    return lemmatize


def lemmatize_token(token: str) -> str:
    normalized = normalize_token(token)
    if not normalized:
        return ""

    simplemma_lemmatize = _get_simplemma_lemmatizer()
    lemma = simplemma_lemmatize(normalized, lang="uk")
    return str(lemma or normalized).lower()


def tokenize_for_sparse(text: str) -> list[str]:
    return [lemma for token in tokenize(text) if (lemma := lemmatize_token(token))]


class DenseEmbedder(ABC):
    dimensions: int

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        raise NotImplementedError


class HashingDenseEmbedder(DenseEmbedder):
    """Lightweight deterministic embedding backend."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions
        LOGGER.info("Hashing embedder initialized | dimensions=%s", dimensions)

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            idx = hash(token) % self.dimensions
            vector[idx] += 1.0

        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class SentenceTransformerEmbedder(DenseEmbedder):
    def __init__(self, model_name: str, local_files_only: bool = False) -> None:
        from sentence_transformers import SentenceTransformer

        started = perf_counter()
        if local_files_only:
            enable_hf_offline_mode()
        model_source = resolve_local_model_source(model_name) if local_files_only else model_name
        if local_files_only:
            ensure_local_model_available(model_name, model_source)
        cache_status = describe_model_cache(model_name)
        LOGGER.info(
            "SentenceTransformer load started | model=%s | source=%s | local_files_only=%s | cache_status=%s | cache_path=%s | hf_home=%s",
            model_name,
            model_source,
            local_files_only,
            cache_status["status"],
            cache_status["path"],
            cache_status["hf_home"],
        )
        self.model = SentenceTransformer(model_source, local_files_only=local_files_only)
        self.dimensions = int(self.model.get_embedding_dimension())
        LOGGER.info(
            "SentenceTransformer load finished | model=%s | dimensions=%s | elapsed=%.2fs",
            model_name,
            self.dimensions,
            perf_counter() - started,
        )

    def embed(self, text: str) -> list[float]:
        vector = self.model.encode(text, normalize_embeddings=True)
        return [float(value) for value in vector]


class TransformersDenseEmbedder(DenseEmbedder):
    """Local embedder for Hugging Face encoder models."""

    def __init__(self, model_name: str, local_files_only: bool = False) -> None:
        from transformers import AutoModel, AutoTokenizer

        started = perf_counter()
        if local_files_only:
            enable_hf_offline_mode()
        model_source = resolve_local_model_source(model_name) if local_files_only else model_name
        if local_files_only:
            ensure_local_model_available(model_name, model_source)
        cache_status = describe_model_cache(model_name)
        LOGGER.info(
            "Transformers embedder load started | model=%s | source=%s | local_files_only=%s | cache_status=%s | cache_path=%s | hf_home=%s",
            model_name,
            model_source,
            local_files_only,
            cache_status["status"],
            cache_status["path"],
            cache_status["hf_home"],
        )
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_source, local_files_only=local_files_only)
        self.model.eval()
        self.dimensions = int(getattr(self.model.config, "hidden_size", 0) or 0)
        LOGGER.info(
            "Transformers embedder load finished | model=%s | dimensions=%s | elapsed=%.2fs",
            model_name,
            self.dimensions,
            perf_counter() - started,
        )

    def embed(self, text: str) -> list[float]:
        import torch
        import torch.nn.functional as functional

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.inference_mode():
            outputs = self.model(**encoded)
            attention_mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            pooled = (outputs.last_hidden_state * attention_mask).sum(dim=1)
            pooled = pooled / attention_mask.sum(dim=1).clamp(min=1e-9)
            normalized = functional.normalize(pooled[0], p=2, dim=0)
        return [float(value) for value in normalized.cpu().tolist()]


class SparseVectorizer:
    """BM25-ready sparse representation based on lemmatized term counts."""

    def vectorize(self, text: str) -> dict[str, float]:
        counts: dict[str, float] = {}
        for token in tokenize_for_sparse(text):
            counts[token] = counts.get(token, 0.0) + 1.0
        return counts


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(l * r for l, r in zip(left, right, strict=False))


def enable_hf_offline_mode() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "true")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "true")
    LOGGER.info(
        "Hugging Face offline mode enabled | HF_HUB_OFFLINE=%s | TRANSFORMERS_OFFLINE=%s",
        os.getenv("HF_HUB_OFFLINE"),
        os.getenv("TRANSFORMERS_OFFLINE"),
    )


def describe_model_cache(model_name: str) -> dict[str, str]:
    cache_path = detect_hf_cache_path(model_name)
    hf_home = os.getenv("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    if cache_path is None:
        return {"status": "unknown", "path": "-", "hf_home": hf_home}
    return {
        "status": "hit" if cache_path.exists() else "miss",
        "path": str(cache_path),
        "hf_home": hf_home,
    }


def detect_hf_cache_path(model_name: str) -> Path | None:
    normalized = f"models--{model_name.replace('/', '--')}"
    search_roots: list[Path] = []

    for env_name in ("SENTENCE_TRANSFORMERS_HOME", "HF_HOME", "TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.getenv(env_name)
        if value:
            search_roots.append(Path(value))

    home = Path.home()
    search_roots.extend(
        [
            home / ".cache" / "huggingface",
            home / ".cache" / "huggingface" / "hub",
            home / ".cache" / "torch" / "sentence_transformers",
        ]
    )

    checked: set[Path] = set()
    for root in search_roots:
        if root in checked:
            continue
        checked.add(root)
        direct_candidate = root / normalized
        if direct_candidate.exists():
            return direct_candidate
        nested_candidate = root / "hub" / normalized
        if nested_candidate.exists():
            return nested_candidate

    for root in checked:
        if root.name == "sentence_transformers":
            sentence_candidate = root / model_name.replace("/", "_")
            if sentence_candidate.exists():
                return sentence_candidate

    default_root = next(iter(checked), None)
    if default_root is None:
        return None
    return default_root / "hub" / normalized


def resolve_local_model_source(model_name: str) -> str:
    candidate = Path(model_name)
    if candidate.exists():
        return str(candidate)

    cache_path = detect_hf_cache_path(model_name)
    if cache_path is None or not cache_path.exists():
        return model_name

    refs_main = cache_path / "refs" / "main"
    if refs_main.exists():
        revision = refs_main.read_text(encoding="utf-8").strip()
        snapshot_path = cache_path / "snapshots" / revision
        if snapshot_path.exists():
            return str(snapshot_path)

    snapshots_root = cache_path / "snapshots"
    if snapshots_root.exists():
        snapshots = sorted(path for path in snapshots_root.iterdir() if path.is_dir())
        if snapshots:
            return str(snapshots[-1])

    return str(cache_path)


def ensure_local_model_available(model_name: str, resolved_source: str) -> None:
    candidate = Path(resolved_source)
    if candidate.exists():
        return

    raise FileNotFoundError(
        "Local embedding model is unavailable in offline mode. "
        f"Model '{model_name}' was not found in the local Hugging Face cache. "
        "Disable LOCAL_FILES_ONLY or download the model cache before running the pipeline."
    )


def build_dense_embedder(settings: Settings) -> DenseEmbedder:
    backend = settings.embedding_backend.lower()
    LOGGER.info(
        "Dense embedder selection started | backend=%s | local_model=%s | local_files_only=%s",
        backend,
        settings.local_embedding_model,
        settings.local_files_only,
    )

    if backend in {"auto", "sentence_transformers", "local"}:
        try:
            return SentenceTransformerEmbedder(
                settings.local_embedding_model,
                local_files_only=settings.local_files_only,
            )
        except Exception:
            LOGGER.exception("SentenceTransformer embedder initialization failed")
            raise

    if backend == "transformers":
        try:
            return TransformersDenseEmbedder(
                settings.local_embedding_model,
                local_files_only=settings.local_files_only,
            )
        except Exception:
            LOGGER.exception("Transformers embedder initialization failed")
            raise

    if backend == "hash":
        LOGGER.info("Using explicit hashing embedder backend | dimensions=%s", settings.dense_vector_size)
        return HashingDenseEmbedder(settings.dense_vector_size)

    raise ValueError(
        "Unsupported EMBEDDING_BACKEND value: "
        f"{settings.embedding_backend}. Supported values: auto, sentence_transformers, local, transformers, hash."
    )
