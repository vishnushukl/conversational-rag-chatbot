"""Integration tests hitting the real FastAPI endpoints via TestClient.

The OpenAI calls inside chat are mocked, but everything else — routing,
validation, file upload, streaming response, error handling — is exercised
exactly as it would be over HTTP.
"""
import io

import pytest
from fastapi.testclient import TestClient

from app import chat, main

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def reset_state():
    chat._sessions.clear()
    yield
    chat._sessions.clear()


# --- /health ---------------------------------------------------------------

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# --- /chat validation ------------------------------------------------------

def test_chat_rejects_empty_message():
    r = client.post("/chat", json={"session_id": "s", "message": "   "})
    assert r.status_code == 400


def test_chat_streams(monkeypatch):
    # Mock the model: no tool calls, then a streamed answer.
    from types import SimpleNamespace

    def fake_stream(text):
        for ch in text:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=ch))])

    class FakeCompletions:
        def create(self, **kw):
            if kw.get("stream"):
                return fake_stream("Hi from Ava!")
            msg = SimpleNamespace(content=None, tool_calls=None, role="assistant")
            msg.model_dump = lambda exclude_none=True: {"role": "assistant"}
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    monkeypatch.setattr(chat, "_client", SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())))
    monkeypatch.setattr(chat.rag, "retrieve", lambda q, *a, **k: [])

    with client.stream("POST", "/chat", json={"session_id": "s", "message": "hi"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    assert body == "Hi from Ava!"


# --- /upload ---------------------------------------------------------------

def test_upload_rejects_bad_extension():
    r = client.post(
        "/upload",
        files={"file": ("malware.exe", io.BytesIO(b"x"), "application/octet-stream")},
    )
    assert r.status_code == 400
    assert "Unsupported" in r.json()["detail"]


def test_upload_text_file(monkeypatch):
    # Mock embeddings so no network call happens during ingest.
    monkeypatch.setattr(
        main.rag, "_embed",
        lambda texts: [[0.1] * 16 for _ in texts],
    )
    content = b"The project deadline is June 15th. The budget is 5000 dollars."
    r = client.post(
        "/upload",
        files={"file": ("plan.txt", io.BytesIO(content), "text/plain")},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["filename"] == "plan.txt"
    assert data["chunks_indexed"] >= 1


# --- /reset ----------------------------------------------------------------

def test_reset():
    chat._sessions["abc"].append({"role": "user", "content": "x"})
    r = client.post("/reset", json={"session_id": "abc"})
    assert r.status_code == 200
    assert "abc" not in chat._sessions
