from __future__ import annotations

from io import BytesIO
import logging
from pathlib import Path
from uuid import uuid4

from rag_app.core.models import SourceDocument


class DocumentLoader:
    """Document loader with explicit parsers for supported formats."""

    text_suffixes = {".txt"}
    supported_suffixes = text_suffixes | {".pdf"}

    def __init__(self) -> None:
        self.logger = logging.getLogger("rag_app.loaders")

    def load_path(self, path: Path) -> SourceDocument:
        suffix = path.suffix.lower()
        if suffix not in self.supported_suffixes:
            raise ValueError(f"Unsupported file format: {suffix}. Add a parser before indexing this file.")

        text, metadata = self._load_from_path(path, suffix)
        return SourceDocument(
            source_id=str(uuid4()),
            title=path.stem,
            text=text,
            source_path=str(path),
            metadata=metadata,
        )

    def load_bytes(self, filename: str, content: bytes) -> SourceDocument:
        path = Path(filename)
        suffix = path.suffix.lower()
        if suffix not in self.supported_suffixes:
            raise ValueError(f"Unsupported file format: {suffix}. Add a parser before indexing this file.")

        if suffix in self.text_suffixes:
            text = content.decode("utf-8")
            metadata = {"suffix": suffix}
        else:
            text, metadata = self._read_pdf_bytes(content)

        return SourceDocument(
            source_id=str(uuid4()),
            title=path.stem or "uploaded_document",
            text=text,
            source_path=filename,
            metadata=metadata,
        )

    def load_text(self, title: str, text: str, source_path: str | None = None) -> SourceDocument:
        return SourceDocument(
            source_id=str(uuid4()),
            title=title,
            text=text,
            source_path=source_path,
        )

    def _load_from_path(self, path: Path, suffix: str) -> tuple[str, dict[str, object]]:
        if suffix in self.text_suffixes:
            return path.read_text(encoding="utf-8"), {"suffix": suffix, "loader_backend": "builtin"}
        text, metadata = self._read_pdf_bytes(path.read_bytes())
        metadata["loader_backend"] = "builtin"
        return text, metadata

    @staticmethod
    def _read_pdf_bytes(content: bytes) -> tuple[str, dict[str, object]]:
        try:
            from pypdf import PdfReader
        except Exception as exc:
            logging.getLogger("rag_app.loaders").exception("PDF parser initialization failed | missing_dependency=pypdf")
            raise ValueError("PDF support requires the 'pypdf' package to be installed.") from exc

        reader = PdfReader(BytesIO(content))
        extracted_pages: list[dict[str, object]] = []
        page_texts: list[str] = []
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            extracted_pages.append({"page": index, "text": text})
            page_texts.append(text)

        text = "\n\n".join(page_texts)
        if not text:
            raise ValueError("PDF text extraction returned empty content.")
        return text, {"suffix": ".pdf", "pages": extracted_pages}
