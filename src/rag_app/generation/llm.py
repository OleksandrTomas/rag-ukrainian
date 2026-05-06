from __future__ import annotations

from rag_app.core.config import Settings
from rag_app.core.logging_utils import get_logger
from rag_app.core.models import TextChunk
from rag_app.generation.langchain_support import build_fallback_generation_chain, build_openai_generation_chain


class AnswerGenerator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.logger = get_logger("rag_app.generation")
        self.openai_chain = None
        self.fallback_chain = None

        if self.settings.openai_api_key:
            try:
                self.openai_chain = build_openai_generation_chain(settings)
                self.logger.info("LangChain OpenAI generation chain initialized")
            except Exception:
                self.logger.exception("LangChain OpenAI generation chain init failed")
                self.openai_chain = None

        try:
            self.fallback_chain = build_fallback_generation_chain()
            self.logger.info("LangChain fallback generation chain initialized")
        except Exception:
            self.logger.exception("LangChain fallback generation chain init failed")
            self.fallback_chain = None

    def generate(self, query: str, chunks: list[TextChunk]) -> str:
        if self.openai_chain is not None:
            try:
                self.logger.info("Generating answer via LangChain OpenAI chain | chunks=%s", len(chunks))
                answer = self.openai_chain.invoke({"query": query, "chunks": chunks})
                self.logger.info("LangChain OpenAI generation completed")
                return str(answer).strip()
            except Exception:
                self.logger.exception("LangChain OpenAI generation failed, falling back to local context response")

        if self.fallback_chain is not None:
            self.logger.info("Returning fallback answer via LangChain runnable | chunks=%s", len(chunks))
            answer = self.fallback_chain.invoke({"query": query, "chunks": chunks})
            return str(answer)

        if not chunks:
            self.logger.info("No chunks available for generation")
            return "У базі знань не знайдено достатньо релевантного контексту для відповіді."

        bullet_points = "\n".join(
            f"- {chunk.metadata.title}: {chunk.text[:220].strip()}..." for chunk in chunks
        )
        self.logger.info("Returning emergency fallback answer from retrieved chunks")
        return (
            "OpenAI API не налаштовано або тимчасово недоступне, тому повертаю зібраний контекст.\n"
            "Найрелевантніші фрагменти:\n"
            f"{bullet_points}"
        )
