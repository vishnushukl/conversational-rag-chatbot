# Ava — Conversational RAG Chatbot

A simple conversational AI assistant that chats naturally, answers questions from
your uploaded documents (RAG), and uses tools (web search, calculator, date/time)
on its own when they help.

Built with **FastAPI + OpenAI GPT-4o + ChromaDB**. Kept deliberately small.

## Features

| Part | What it does |
|------|--------------|
| **1. Chat API** | `POST /chat` streams replies. Multi-turn history per session. A persona system prompt ("Ava"). |
| **2. RAG** | `POST /upload` ingests a PDF/TXT/MD file → chunks → OpenAI embeddings → ChromaDB. Questions retrieve relevant chunks as context. Says so clearly when the answer isn't in the docs. |
| **3. Agent tools** | Web search (DuckDuckGo, no key), calculator (safe arithmetic), current date/time. The model decides when to call them. |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then add your OPENAI_API_KEY
```

## Run

```bash
uvicorn app.main:app --reload
```

Open http://localhost:8000 for the web UI, or use the API directly.

## API

**Chat (streaming):**
```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"s1","message":"What is 15% of 240?"}'
```

**Upload a document:**
```bash
curl -X POST http://localhost:8000/upload -F "file=@mydoc.pdf"
```

**Reset a session:**
```bash
curl -X POST http://localhost:8000/reset \
  -H "Content-Type: application/json" -d '{"session_id":"s1"}'
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

45 tests, no real API calls (the OpenAI client and DuckDuckGo are mocked):

- **tools** — calculator happy paths + rejection of `1/0`, `__import__`, `eval`,
  type errors, bare names; datetime; web-search formatting / empty / network-error.
- **RAG** — chunking (overlap, whitespace, empty), text + PDF reading,
  ingest→retrieve round-trip, empty-file rejection. Each RAG test gets a clean
  collection so results are deterministic.
- **agent loop** — plain reply, multi-turn history, single + multi-round tool
  calls, unknown tool, **malformed tool arguments** (regression test), RAG
  context injection, session reset.
- **HTTP API** — `/health`, `/chat` streaming + empty-message rejection,
  `/upload` success + bad-extension rejection, `/reset` — via FastAPI TestClient.

## How it works

```
user message
   │
   ├─ retrieve relevant chunks from ChromaDB  ──► added as CONTEXT
   │
   ├─ agent loop: model may call tools (web_search / calculator / current_datetime)
   │              tool results fed back until the model is ready to answer
   │
   └─ final answer streamed back token-by-token
```

- **History** lives in memory per `session_id` (`app/chat.py`). Swap for Redis/DB in production.
- **Chunking**: 800-char windows with 150-char overlap (`app/config.py`).
- **Retrieval**: top-4 chunks by cosine similarity.

## Project layout

```
app/
  config.py   # settings + system prompt
  rag.py      # read → chunk → embed → store → retrieve
  tools.py    # web search, calculator, datetime (+ OpenAI schemas)
  chat.py     # agent loop: history + RAG context + tools + streaming
  main.py     # FastAPI endpoints
static/
  index.html  # minimal chat UI
```
