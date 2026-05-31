"""Shared test setup.

The app instantiates an OpenAI client at import time and calls require_api_key(),
so we set a dummy key BEFORE importing app modules. No real network calls are made
in the tests — embeddings and chat completions are monkeypatched.
"""
import os
import tempfile

os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy")
# Isolate the vector DB into a temp dir so tests never touch real data/.
os.environ.setdefault("VECTOR_DB_DIR", tempfile.mkdtemp(prefix="chroma-test-"))
