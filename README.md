# DocuMind

[![CI](https://github.com/RoushanRaj-cmd/DocuMind/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/DocuMind/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Containerized document intelligence and Retrieval-Augmented Generation (RAG) workspace for technical papers, textbooks, and policy PDFs. Combines **dual-mode PDF ingestion** (offline **YOLO instance segmentation + PyMuPDF mask-filtered structuring** or cloud **LlamaParse**), dense vector retrieval (**ChromaDB + LlamaIndex + Groq**), citation-backed Q&A, structured executive briefings, and async two-host audio overviews (**Edge-TTS**).

> *Note: This repository consolidates the standalone `book_rag_agent` YOLO + PyMuPDF textbook extractor directly into `modules/layout_extractor/`, enabling both offline layout-aware RAG ingestion and batch PDF-to-JSON/HTML extraction from one codebase.*

## System Architecture

```mermaid
flowchart TB
    PDF["PDF Upload<br/>(Chainlit UI or CLI)"] --> ROUTER["Dual-Mode Ingestion<br/>auto / layout / llamaparse"]

    subgraph LOCAL["Local Layout Extractor (modules/layout_extractor)"]
        YOLO["YOLO Segmentation<br/>Equations, Tables, Figures"]
        PYMU["PyMuPDF Span Filter<br/>Suppress Masked Regions"]
        TREE["DocumentBuilder<br/>Chapters & Sections JSON"]
        YOLO --> PYMU --> TREE
    end

    subgraph CLOUD["Cloud Parser (Optional)"]
        LP["LlamaParse<br/>PDF to Markdown"]
    end

    ROUTER -->|Offline / Weights| YOLO
    ROUTER -->|Cloud API Key| LP

    TREE --> EMB["all-MiniLM-L6-v2<br/>384-d Embeddings"]
    LP --> EMB
    EMB --> CHROMA["ChromaDB<br/>Persistent Vector Store"]

    USER["Chat Query"] --> RL["Sliding-Window Limiter<br/>Redis or In-Memory"]
    RL --> QE["LlamaIndex Engine<br/>Groq llama-3.1-8b"]
    CHROMA --> QE

    QE --> QA["Cited Answers &<br/>Executive Briefings"]
    QE --> TTS["Async Edge-TTS<br/>Two-Host MP3 Podcast"]
    QE --> SQL["SQLAlchemy Layer<br/>SQLite / Postgres"]
```

## How It Works End to End

### 1. Dual-Mode Document Ingestion (`modules/ingestion.py` & `modules/layout_extractor/`)
Standard PDF text extractors dump garbled labels from inside figures, multi-column callout boxes, and chemical/mathematical equations directly into body prose, degrading embedding quality. DocuMind solves this with two interchangeable backends selected via `INGESTION_MODE`:

- **Local Layout-Aware Pipeline (`layout`):**
  1. Renders each page via PyMuPDF (`fitz`) at `2.5x` zoom and runs YOLO instance segmentation (`yolo_segmentation.py`) across `image`, `equation`, `table`, and `activity` classes.
  2. Exports transparent RGBA PNG crops for every detected graphical region (`assets/extracted/<class>/`).
  3. Maps each PDF text span center into pixel coordinates and drops any span falling inside a segmentation mask (`pdf_extractor.py`), then interleaves body paragraphs and `element_ref` pointers sorted by vertical (`y`) coordinate.
  4. Strips recurring page headers/reprint stamps, repairs hyphenated line breaks (`text_cleaner.py`), builds a hierarchical `chapters -> sections -> content` JSON tree (`document_structurer.py`), renders an HTML verification preview (`html_renderer.py`), and serializes clean section-headed Markdown for RAG chunking.
  5. When no YOLO weights are provided, the pipeline still runs cleanly in pure PyMuPDF structuring mode with zero external API calls.
- **Cloud Parser (`llamaparse`):** Uses `LlamaParse` to convert dense multi-column research papers directly into Markdown when `LLAMA_CLOUD_API_KEY` is configured.

### 2. Lazy-Initialized Dense Retrieval (`modules/rag.py`)
- Embeddings (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions) and the Groq client (`llama-3.1-8b-instant`) are initialized lazily on first indexing/query call rather than at module import time.
- Chunks are persisted to disk in `ChromaDB` (`CHROMA_DB_PATH`) so previously indexed collections survive container restarts.

### 3. Notebook-Style Briefings & Two-Host Audio (`modules/notebook_utils.py` & `modules/audio.py`)
- Immediately after indexing, DocuMind prompts the query engine to produce a structured briefing (`Executive Summary`, `Key Insights`, `Critical Data/Methodology`) and up to 3 clickable follow-up question buttons.
- Clicking **Generate Audio Overview** scripts a 2-minute dialogue between two personas (`Alex` and `Jamie`), parses speaker turns with `parse_dialogue_script()`, and streams neural voices (`en-US-GuyNeural`, `en-US-AriaNeural`) asynchronously via `edge-tts` into an inline MP3 player.

### 4. Concurrency Control & Persistence (`utils/rate_limiter.py`, `app.py`)
- Every user message passes through a per-session sliding-window `RateLimiter`. When `REDIS_URL` is reachable, it uses atomic Redis sorted-set pipelines (`ZREMRANGEBYSCORE` + `ZCARD` + `ZADD`); if Redis is absent (local dev), it falls back cleanly to an in-memory `deque` window.
- Uploaded filenames are sanitized with `os.path.basename()`, and Chainlit chat state is persisted via `SQLAlchemyDataLayer` (`sqlite+aiosqlite` by default).

## Project Structure

```text
.
├── app.py                                 # Chainlit UI callbacks & session management
├── chainlit.md                            # Welcome screen copy
├── modules/
│   ├── ingestion.py                       # Auto / layout / LlamaParse ingestion router
│   ├── rag.py                             # Lazy model config & persistent ChromaDB engine
│   ├── notebook_utils.py                  # Briefing, follow-up questions & script prompts
│   ├── audio.py                           # Dialogue parser & async Edge-TTS synthesizer
│   └── layout_extractor/                  # Offline PDF-to-JSON/HTML extraction subsystem
│       ├── yolo_segmentation.py           # YOLO mask prediction & RGBA asset cropping
│       ├── pdf_extractor.py               # Mask-filtered PyMuPDF span extraction
│       ├── text_cleaner.py                # Header stripping & hyphen/paragraph repair
│       ├── document_structurer.py         # Hierarchical chapter/section JSON builder
│       ├── html_renderer.py               # Standalone HTML verification preview
│       ├── pipeline.py                    # Extraction orchestrator & Markdown serializer
│       └── cli.py                         # Batch extraction CLI (`python -m modules.layout_extractor.cli`)
├── utils/
│   ├── logger.py                          # Rotating file + stdout logger
│   ├── exceptions.py                      # Typed domain exceptions & logging decorators
│   └── rate_limiter.py                    # Redis-backed sliding-window limiter
├── tests/                                 # Unit tests (RAG, audio, limiter, YOLO masks, structuring)
├── Dockerfile
├── docker-compose.yml                     # Chainlit app + Redis + persistent volumes
└── .env.example
```

## Configuration

Copy `.env.example` to `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | *(required for Q&A)* | Groq API key for `llama-3.1-8b-instant` |
| `INGESTION_MODE` | `auto` | `auto` (YOLO if weights exist, else LlamaParse if key set, else PyMuPDF), `layout`, or `llamaparse` |
| `YOLO_MODEL_PATH` | `models/best.pt` | Optional trained YOLO segmentation weights for local extraction |
| `LLAMA_CLOUD_API_KEY` | *(optional)* | Required only when using cloud `LlamaParse` |
| `CHROMA_DB_PATH` | `./chroma_db` | Persistent ChromaDB directory |
| `DATABASE_URL` | `sqlite+aiosqlite:///data/chainlit.db` | Chainlit SQLAlchemy connection string |
| `REDIS_URL` | `redis://localhost:6379/0` | Optional Redis instance for distributed rate limiting |
| `RATE_LIMIT_MAX_REQUESTS` | `20` | Max queries per session per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding window duration in seconds |

## Quickstart

### 1. Interactive RAG App (Docker Compose)

```bash
cp .env.example .env
# Set GROQ_API_KEY (and optionally YOLO_MODEL_PATH or LLAMA_CLOUD_API_KEY)
docker compose up --build
```

Open `http://localhost:8000`.

### 2. Local Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
chainlit run app.py --port 8000
```

### 3. Standalone Batch Textbook PDF-to-JSON / HTML Extraction

```bash
# With YOLO segmentation weights (masks out figures/equations/tables)
python -m modules.layout_extractor.cli \
  --pdf path/to/chapter.pdf \
  --model models/best.pt \
  --output data/processed \
  --html

# Pure PyMuPDF structuring mode (no GPU/weights required)
python -m modules.layout_extractor.cli --pdf path/to/chapter.pdf --output data/processed --html
```

## Testing & Linting

```bash
ruff check app.py modules utils tests
pytest -v
```
