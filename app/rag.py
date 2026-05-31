"""Document ingestion and retrieval (RAG).

Reads PDF/text files, splits them into overlapping chunks, embeds the chunks
with OpenAI, and stores them in a persistent ChromaDB collection. At query
time it embeds the question and returns the most relevant chunks.
"""
from __future__ import annotations

import os
import uuid

import chromadb
from openai import OpenAI
from pypdf import PdfReader

from . import config

_client = OpenAI(api_key=config.require_api_key())

# Persistent vector store so uploaded docs survive restarts.
os.makedirs(config.VECTOR_DB_DIR, exist_ok=True)
_chroma = chromadb.PersistentClient(path=config.VECTOR_DB_DIR)
_collection = _chroma.get_or_create_collection(
    name="documents", metadata={"hnsw:space": "cosine"}
)


def _read_file(path: str) -> str:
    """Extract plain text from a PDF or text file."""
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _chunk(text: str) -> list[str]:
    """Split text into overlapping character windows."""
    text = " ".join(text.split())  # normalise whitespace
    size, overlap = config.CHUNK_SIZE, config.CHUNK_OVERLAP
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return [c for c in chunks if c.strip()]


def _embed(texts: list[str]) -> list[list[float]]:
    resp = _client.embeddings.create(model=config.EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def ingest(path: str, source_name: str) -> int:
    """Ingest a file into the vector store. Returns the number of chunks stored."""
    text = _read_file(path)
    if not text.strip():
        raise ValueError("No extractable text found in the file.")

    chunks = _chunk(text)
    embeddings = _embed(chunks)
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": source_name} for _ in chunks]

    _collection.add(
        ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas
    )
    return len(chunks)


def retrieve(question: str, top_k: int = config.TOP_K) -> list[dict]:
    """Return the most relevant chunks for a question."""
    if _collection.count() == 0:
        return []
    query_emb = _embed([question])[0]
    res = _collection.query(query_embeddings=[query_emb], n_results=top_k)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    return [
        {"text": d, "source": m.get("source", "?"), "distance": dist}
        for d, m, dist in zip(docs, metas, dists)
    ]


def has_documents() -> bool:
    return _collection.count() > 0
