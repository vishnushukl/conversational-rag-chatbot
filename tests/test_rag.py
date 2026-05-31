"""Tests for RAG: file reading, chunking, ingest/retrieve (embeddings mocked)."""
import hashlib

import pytest

from app import config, rag


# --- chunking --------------------------------------------------------------

def test_chunk_overlap_and_coverage():
    text = "word " * 1000
    chunks = rag._chunk(text)
    assert len(chunks) > 1
    assert all(len(c) <= config.CHUNK_SIZE for c in chunks)
    # Overlap: the tail of chunk[0] should reappear at the start of chunk[1].
    tail = chunks[0][-config.CHUNK_OVERLAP:]
    assert tail[:20] in chunks[1]


def test_chunk_short_text():
    assert rag._chunk("just a short sentence") == ["just a short sentence"]


def test_chunk_empty():
    assert rag._chunk("   ") == []


def test_chunk_normalises_whitespace():
    assert rag._chunk("a\n\n  b\t c") == ["a b c"]


# --- file reading ----------------------------------------------------------

def test_read_text_file(tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("hello world", encoding="utf-8")
    assert rag._read_file(str(p)) == "hello world"


def test_read_pdf(tmp_path):
    pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas
    pdf = tmp_path / "doc.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(100, 750, "Invoice total is 4200 dollars")
    c.save()
    assert "Invoice" in rag._read_file(str(pdf))


# --- ingest + retrieve with mocked embeddings ------------------------------

def _fake_embedding(text: str, dim: int = 16):
    """Deterministic pseudo-embedding from a hash (same text -> same vector)."""
    h = hashlib.sha256(text.lower().encode()).digest()
    return [b / 255.0 for b in h[:dim]]


@pytest.fixture
def mock_embed(monkeypatch):
    monkeypatch.setattr(rag, "_embed", lambda texts: [_fake_embedding(t) for t in texts])


@pytest.fixture(autouse=True)
def clean_collection():
    """Give each RAG test an empty vector store so results are deterministic
    regardless of what other tests (e.g. the /upload API test) have ingested."""
    rag._chroma.delete_collection("documents")
    rag._collection = rag._chroma.get_or_create_collection(
        name="documents", metadata={"hnsw:space": "cosine"}
    )
    yield


def test_ingest_and_retrieve(tmp_path, mock_embed):
    doc = tmp_path / "facts.txt"
    doc.write_text(
        "The Eiffel Tower is in Paris. The capital of Japan is Tokyo.",
        encoding="utf-8",
    )
    n = rag.ingest(str(doc), source_name="facts.txt")
    assert n >= 1
    assert rag.has_documents() is True

    results = rag.retrieve("Where is the Eiffel Tower?")
    assert len(results) >= 1
    assert all({"text", "source", "distance"} <= set(r) for r in results)
    # The persistent collection is shared across the test session, so other
    # tests' docs may also be present. What matters is that the doc we just
    # ingested is retrievable and its chunk text comes back intact.
    sources = {r["source"] for r in results}
    assert "facts.txt" in sources
    facts_chunk = next(r for r in results if r["source"] == "facts.txt")
    assert "Eiffel" in facts_chunk["text"]


def test_ingest_empty_file_raises(tmp_path, mock_embed):
    empty = tmp_path / "empty.txt"
    empty.write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError):
        rag.ingest(str(empty), source_name="empty.txt")


def test_retrieve_returns_list(mock_embed):
    assert isinstance(rag.retrieve("anything"), list)
