from __future__ import annotations

import re
from uuid import uuid4

from rag_app.core.models import ChunkMetadata, SourceDocument, TextChunk


class RecursiveChunker:
    """Simple recursive-style chunker with paragraph-first splitting."""

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 100) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, document: SourceDocument) -> list[TextChunk]:
        if self._has_page_payload(document):
            return self._split_pdf_document(document)

        chunks = self._split_text(document.text)
        return [self._build_chunk(document, chunk_text, idx) for idx, chunk_text in enumerate(chunks, start=1)]

    def _split_pdf_document(self, document: SourceDocument) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        pages = document.metadata.get("pages", [])
        chunk_index = 1

        for page_entry in pages:
            if not isinstance(page_entry, dict):
                continue
            page_number = page_entry.get("page")
            page_text = str(page_entry.get("text", "")).strip()
            if not page_text:
                continue

            page_chunks = self._split_text(page_text)
            for chunk_text in page_chunks:
                chunks.append(self._build_chunk(document, chunk_text, chunk_index, page=page_number))
                chunk_index += 1

        return chunks

    def _split_text(self, text: str) -> list[str]:
        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        chunks: list[str] = []
        current = ""

        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current)
            paragraph_chunks = self._split_paragraph(paragraph)
            if not paragraph_chunks:
                current = ""
                continue

            chunks.extend(paragraph_chunks[:-1])
            current = paragraph_chunks[-1]

        if current:
            chunks.append(current)

        return chunks

    def _split_paragraph(self, paragraph: str) -> list[str]:
        if len(paragraph) <= self.chunk_size:
            return [paragraph]

        sentences = self._split_sentences(paragraph)
        if len(sentences) <= 1:
            return self._split_sentence_into_words(paragraph)

        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current)

            if len(sentence) <= self.chunk_size:
                current = sentence
                continue

            word_chunks = self._split_sentence_into_words(sentence)
            chunks.extend(word_chunks[:-1])
            current = word_chunks[-1] if word_chunks else ""

        if current:
            chunks.append(current)
        return chunks

    def _split_sentence_into_words(self, sentence: str) -> list[str]:
        if len(sentence) <= self.chunk_size:
            return [sentence]

        words = sentence.split()
        if not words:
            return self._split_raw_text(sentence)

        chunks: list[str] = []
        current_words: list[str] = []
        overlap_words = max(1, self.chunk_overlap // 6)

        for word in words:
            candidate_words = current_words + [word]
            candidate = " ".join(candidate_words)
            if len(candidate) <= self.chunk_size:
                current_words = candidate_words
                continue

            if current_words:
                chunks.append(" ".join(current_words))
                current_words = current_words[-overlap_words:] + [word]
                if len(" ".join(current_words)) <= self.chunk_size:
                    continue

            raw_chunks = self._split_raw_text(word)
            chunks.extend(raw_chunks[:-1])
            current_words = [raw_chunks[-1]] if raw_chunks else []

        if current_words:
            chunks.append(" ".join(current_words))
        return chunks

    def _split_raw_text(self, text: str) -> list[str]:
        chunks: list[str] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            start += step
        return chunks

    @staticmethod
    def _split_sentences(paragraph: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+", paragraph.strip())
        return [part.strip() for part in parts if part.strip()]

    def _build_chunk(self, document: SourceDocument, text: str, index: int, page: int | None = None) -> TextChunk:
        chunk_id = str(uuid4())
        metadata = ChunkMetadata(
            source_id=document.source_id,
            title=document.title,
            chunk_id=chunk_id,
            source_path=document.source_path,
            page=int(page) if isinstance(page, int) else None,
            extra={
                "chunk_index": index,
                "source_chunk_key": f"{document.source_id}-{index}",
                "chunking_strategy": "paragraph_sentence_word",
            },
        )
        return TextChunk(chunk_id=chunk_id, text=text, metadata=metadata)

    @staticmethod
    def _has_page_payload(document: SourceDocument) -> bool:
        pages = document.metadata.get("pages")
        return isinstance(pages, list) and bool(pages)
