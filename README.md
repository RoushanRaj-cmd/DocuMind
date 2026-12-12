# DocuMind

[![CI](https://github.com/RoushanRaj-cmd/DocuMind/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/DocuMind/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Containerized Retrieval-Augmented Generation (RAG) workspace for querying PDFs with source citations, automated executive briefings, and two-voice audio overviews.

## Architecture

```mermaid
flowchart LR
    U["User (Chainlit UI)"] --> RL["Sliding-Window Rate Limiter\n(Redis / In-Memory Fallback)"]
    U -->|PDF Upload| P["LlamaParse\nPDF -> Markdown"]
    P --> E["all-MiniLM-L6-v2\n384-d Dense Embeddings"]
    E --> DB["ChromaDB\nPersistent Vector Store"]
    RL --> QE["LlamaIndex Query Engine\nGroq (llama-3.1-8b-instant)"]
    DB --> QE
    QE --> SQL["SQLAlchemy Data Layer\n(SQLite / Postgres)"]
    QE --> TTS["Async Edge-TTS\nTwo-Host Audio Briefing"]
```

## Features

- **Layout-Aware Ingestion:** Parses multi-column PDFs and tables into Markdown via `LlamaParse`.
- **Local Embeddings + Fast Inference:** Embeds chunks locally with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) into persistent `ChromaDB` and queries via Groq `llama-3.1-8b-instant`.
- **Citation-Backed Q&A:** Surfaces retrieved chunks as side-panel source citations alongside each answer.
- **Automated Briefings & Audio Overviews:** Generates a structured summary, follow-up action buttons, and a two-host MP3 podcast via async `edge-tts`.
- **Session Persistence & Rate Limiting:** Stores chat history via `SQLAlchemy` (`aiosqlite`) and enforces per-session sliding-window quotas backed by Redis (falling back cleanly to in-memory limiting when Redis is absent).

## Project Structure

```text
.
├── app.py                     # Chainlit entry point & session callbacks
├── chainlit.md                # Welcome screen copy
├── modules/
│   ├── ingestion.py           # LlamaParse PDF loader
│   ├── rag.py                 # Lazy model config & ChromaDB query engine
│   ├── notebook_utils.py      # Briefing, suggested questions & script prompts
│   └── audio.py               # Dialogue parser & async Edge-TTS synthesizer
├── utils/
│   ├── logger.py              # Rotating file + stdout logger
│   ├── exceptions.py          # Domain exceptions & logging decorators
│   └── rate_limiter.py        # Redis-backed sliding-window rate limiter
├── tests/                     # Unit tests (mocked LLM & TTS)
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Configuration

Copy `.env.example` to `.env` and fill in your API keys:

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Groq API key for `llama-3.1-8b-instant` |
| `LLAMA_CLOUD_API_KEY` | *(required)* | LlamaCloud key for `LlamaParse` |
| `CHROMA_DB_PATH` | `./chroma_db` | Persistent ChromaDB directory |
| `DATABASE_URL` | `sqlite+aiosqlite:///data/chainlit.db` | Chainlit SQLAlchemy connection string |
| `REDIS_URL` | `redis://localhost:6379/0` | Optional Redis URL for distributed rate limiting |
| `RATE_LIMIT_MAX_REQUESTS` | `20` | Max queries per session per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding window duration in seconds |

## Quickstart

### Docker Compose (Recommended)

```bash
cp .env.example .env
# Add GROQ_API_KEY and LLAMA_CLOUD_API_KEY to .env
docker compose up --build
```

Open `http://localhost:8000`.

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
chainlit run app.py --port 8000
```

## Testing & Linting

```bash
ruff check app.py modules utils tests
pytest -v
```
