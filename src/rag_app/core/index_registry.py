from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class IndexRegistry:
    def __init__(self, registry_path: Path) -> None:
        self.registry_path = registry_path
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

    def get_status(self, path: str | Path) -> dict[str, Any]:
        resolved = self._normalize_path(path)
        fingerprint = self._fingerprint_file(resolved)
        record = self._load().get(str(resolved))
        if not record:
            return {"path": str(resolved), "indexed": False, "reason": "not_indexed"}
        if record.get("fingerprint") != fingerprint:
            return {
                "path": str(resolved),
                "indexed": False,
                "reason": "content_changed",
                "indexed_at": record.get("indexed_at"),
                "source_id": record.get("source_id"),
                "chunk_count": record.get("chunk_count"),
            }
        return {
            "path": str(resolved),
            "indexed": True,
            "reason": "already_indexed",
            "indexed_at": record.get("indexed_at"),
            "source_id": record.get("source_id"),
            "chunk_count": record.get("chunk_count"),
        }

    def is_indexed(self, path: str | Path) -> bool:
        return bool(self.get_status(path)["indexed"])

    def mark_indexed(
        self,
        path: str | Path,
        *,
        source_id: str,
        chunk_count: int,
        artifact_dir: Path,
        title: str,
        indexed_at: str,
    ) -> None:
        resolved = self._normalize_path(path)
        payload = self._load()
        payload[str(resolved)] = {
            "fingerprint": self._fingerprint_file(resolved),
            "source_id": source_id,
            "chunk_count": chunk_count,
            "artifact_dir": str(artifact_dir),
            "title": title,
            "indexed_at": indexed_at,
        }
        self._save(payload)

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.registry_path.exists():
            return {}
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _save(self, payload: dict[str, dict[str, Any]]) -> None:
        self.registry_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _normalize_path(path: str | Path) -> Path:
        resolved = Path(path).resolve()
        if not resolved.exists() or not resolved.is_file():
            raise ValueError(f"File does not exist: {resolved}")
        return resolved

    @staticmethod
    def _fingerprint_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
