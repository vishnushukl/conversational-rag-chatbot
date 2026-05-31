"""Central configuration loaded from environment variables."""
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

# Where the persistent Chroma DB lives
VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "data/chroma")

# RAG chunking
CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150     # overlap between chunks
TOP_K = 4               # chunks retrieved per question

SYSTEM_PROMPT = (
    "You are Ava, a warm, knowledgeable assistant who chats naturally with people. "
    "Speak conversationally — like a thoughtful colleague, not a search engine. "
    "Be concise but friendly, and never invent facts.\n\n"
    "You have access to tools: a web search, a calculator, and the current date/time. "
    "Decide on your own when a tool would help and use it, rather than guessing.\n\n"
    "When the user has uploaded documents, relevant excerpts may be provided to you as "
    "CONTEXT. Prefer that context when answering questions about their documents. "
    "If the answer is not contained in the provided context, say so clearly and plainly "
    "(e.g. \"I couldn't find that in your document\") instead of making something up."
)


def require_api_key() -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return OPENAI_API_KEY
