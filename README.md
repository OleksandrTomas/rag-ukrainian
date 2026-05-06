# Ukrainian RAG Pipeline

Локальний RAG-проєкт для індексації документів, збереження бази знань у `Qdrant` і виконання запитів через web UI або API.

## Що робить проєкт

Система є RAG конвеєром:
- читає документи з `data/raw`
- очищає текст і розбиває його на чанки
- будує dense і sparse представлення
- зберігає індекс у `Qdrant`
- знаходить релевантні фрагменти для запиту
- rerank-ить знайдені чанки
- генерує відповідь на основі отриманого контексту

Проєкт орієнтований на локальний запуск. Індексація документів виконується лише через CLI, а бекенд використовується для query/UI.

## Основні можливості

- локальна індексація документів через `scripts/index_raw.py`
- hybrid retrieval: dense + sparse
- підтримка `Qdrant`
- локальні embedding-моделі через Hugging Face / `sentence-transformers`
- reranking
- `FastAPI` бекенд для запитів
- простий фронтенд для надсилання запитань та отримання відповідей і джерел

## Структура роботи

Є два основні режими:

1. Локальна індексація документів
   Документи читаються з `data/raw` і індексуються у Qdrant.

2. Онлайн-запити
   Бекенд обробляє запити з фронтенду через ендпоінти для вже проіндексованої бази знань.

Вимоги:
- `Python 3.11+`
- [`uv`](https://docs.astral.sh/uv/)
- `Docker`

## Швидкий старт

### 1. Створити середовище і встановити залежності

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1 (windows)
pip install uv
uv sync
```

### 2. Створити `.env`

```powershell
Copy-Item .env.example .env
```

### 3. Підняти `Qdrant`

```powershell
docker compose up -d
```

### 4. Додати документи в `data/raw`


### 5. Запустити індексацію

```powershell
uv run python .\scripts\index_raw.py
```

### 6. Запустити backend

```powershell
uv run uvicorn rag_app.api.main:app
```

### 7. Відкрити UI

- [http://127.0.0.1:8000](http://127.0.0.1:8000)

## Конфігурація

Змінні описані в [.env.example](.env.example).

Найважливіші:

```env
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini

EMBEDDING_BACKEND=local
LOCAL_EMBEDDING_MODEL=intfloat/multilingual-e5-large

USE_QDRANT=true
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=rag_knowledge_base
QDRANT_API_KEY=

CHUNK_SIZE=700
CHUNK_OVERLAP=100
RETRIEVAL_CANDIDATES=8
RERANK_TOP_N=4
```

### Офлайн-режим локальних моделей

Для повністю локального режиму можна використовувати:

```env
LOCAL_FILES_ONLY=true
HF_HUB_OFFLINE=true
TRANSFORMERS_OFFLINE=true
```

Це слід вмикати лише тоді, коли потрібні Hugging Face моделі вже є в локальному кеші.