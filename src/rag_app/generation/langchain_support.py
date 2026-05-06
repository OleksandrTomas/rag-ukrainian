from __future__ import annotations

from rag_app.core.config import Settings
from rag_app.core.models import TextChunk


def to_langchain_documents(chunks: list[TextChunk]):
    from langchain_core.documents import Document

    documents = []
    for chunk in chunks:
        metadata = {
            "source_id": chunk.metadata.source_id,
            "title": chunk.metadata.title,
            "chunk_id": chunk.metadata.chunk_id,
            "source_path": chunk.metadata.source_path,
            "page": chunk.metadata.page,
            **chunk.metadata.extra,
        }
        documents.append(Document(page_content=chunk.text, metadata=metadata))
    return documents


def format_documents_context(chunks: list[TextChunk]) -> str:
    documents = to_langchain_documents(chunks)
    context_parts: list[str] = []
    for index, document in enumerate(documents, start=1):
        title = document.metadata.get("title", "Без назви")
        page = document.metadata.get("page")
        page_suffix = f", сторінка {page}" if page is not None else ""
        context_parts.append(f"[Джерело {index}: {title}{page_suffix}]\n{document.page_content}")
    return "\n\n".join(context_parts)


def build_chat_prompt_template():
    from langchain_core.prompts import ChatPromptTemplate

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Ти є модулем генерації для RAG-системи. "
                "Відповідай лише на основі наданого контексту. "
                "Якщо в контексті недостатньо даних, прямо скажи про це. "
                "Мова відповіді: українська.",
            ),
            (
                "human",
                "Запит користувача:\n{query}\n\n"
                "Контекст:\n{context}\n\n"
                "Сформуй стислу, фактологічну відповідь і коротко вкажи, на які джерела ти спирався.",
            ),
        ]
    )


def build_langchain_prompt(query: str, chunks: list[TextChunk]) -> str:
    template = build_chat_prompt_template()
    prompt_value = template.invoke(
        {
            "query": query,
            "context": format_documents_context(chunks),
        }
    )
    return prompt_value.to_string()


def build_openai_generation_chain(settings: Settings):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnableLambda
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        timeout=60,
        temperature=0,
    )
    return (
        RunnableLambda(
            lambda data: {
                "query": data["query"],
                "context": format_documents_context(data["chunks"]),
            }
        )
        | build_chat_prompt_template()
        | llm
        | StrOutputParser()
    )


def build_fallback_generation_chain():
    from langchain_core.runnables import RunnableLambda

    return RunnableLambda(
        lambda data: format_fallback_answer(data["chunks"]),
        name="fallback_generation_chain",
    )


def format_fallback_answer(chunks: list[TextChunk]) -> str:
    if not chunks:
        return "У базі знань не знайдено достатньо релевантного контексту для відповіді."

    bullet_points = "\n".join(
        f"- {chunk.metadata.title}: {chunk.text[:220].strip()}..." for chunk in chunks
    )
    return (
        "OpenAI API не налаштовано або тимчасово недоступне, тому повертаю зібраний контекст.\n"
        "Найрелевантніші фрагменти:\n"
        f"{bullet_points}"
    )
