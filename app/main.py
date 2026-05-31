"""FastAPI application exposing the chatbot.

Endpoints:
  POST /chat     -> streaming chat reply (text/event-stream-ish plain stream)
  POST /upload   -> ingest a PDF/text file into the vector store
  POST /reset    -> clear a session's conversation history
  GET  /         -> minimal web UI
"""
from __future__ import annotations

import os
import shutil

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import chat, rag

app = FastAPI(title="Ava — Conversational RAG Chatbot")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
ALLOWED_EXT = {".pdf", ".txt", ".md"}


class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(400, "Message cannot be empty.")
    return StreamingResponse(
        chat.stream_reply(req.session_id, req.message),
        media_type="text/plain",
    )


@app.post("/upload")
async def upload_endpoint(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use PDF, TXT, or MD.")

    dest = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        n_chunks = rag.ingest(dest, source_name=file.filename)
    except Exception as e:
        raise HTTPException(400, f"Could not process file: {e}")

    return {"filename": file.filename, "chunks_indexed": n_chunks}


class ResetRequest(BaseModel):
    session_id: str = "default"


@app.post("/reset")
def reset_endpoint(req: ResetRequest):
    chat.reset_session(req.session_id)
    return {"status": "cleared", "session_id": req.session_id}


@app.get("/health")
def health():
    return {"status": "ok", "has_documents": rag.has_documents()}


@app.get("/")
def index():
    return FileResponse("static/index.html")
