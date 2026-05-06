from __future__ import annotations

from rag_app.core.models import TextChunk


def build_prompt(query: str, chunks: list[TextChunk]) -> str:
    try:
        from rag_app.generation.langchain_support import build_langchain_prompt

        return build_langchain_prompt(query, chunks)
    except Exception:
        pass

    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        page_suffix = f", сторінка {chunk.metadata.page}" if chunk.metadata.page is not None else ""
        context_parts.append(f"[Джерело {index}: {chunk.metadata.title}{page_suffix}]\n{chunk.text}")
    context = "\n\n".join(context_parts)
    return (
        "Ти є модулем генерації для RAG-системи.\n"
        "Відповідай лише на основі наданого контексту.\n"
        "Якщо в контексті недостатньо даних, прямо скажи про це.\n"
        "Мова відповіді: українська.\n\n"
        f"Запит користувача:\n{query}\n\n"
        f"Контекст:\n{context}\n\n"
        "Сформуй стислу, фактологічну відповідь і коротко вкажи, на які джерела ти спирався."
    )
