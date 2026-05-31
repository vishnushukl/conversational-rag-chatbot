"""Conversational agent: history, RAG context, tool-calling, and streaming.

A simple agent loop:
  1. Build messages = system prompt + (RAG context) + conversation history.
  2. Ask the model. If it requests tools, run them and loop again.
  3. Once it has no more tool calls, stream the final answer to the user.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterator

from openai import OpenAI

from . import config, rag, tools

_client = OpenAI(api_key=config.require_api_key())

# In-memory conversation store: {session_id: [messages]}.
# Simple by design — swap for Redis/DB in production.
_sessions: dict[str, list[dict]] = defaultdict(list)

MAX_TOOL_ROUNDS = 5


def _build_context_message(question: str) -> dict | None:
    """Retrieve relevant document chunks and format them as a context message."""
    chunks = rag.retrieve(question)
    if not chunks:
        return None
    blocks = [f"[from {c['source']}]\n{c['text']}" for c in chunks]
    content = (
        "CONTEXT from the user's uploaded documents (use this to answer if relevant; "
        "if the answer isn't here, say you couldn't find it):\n\n"
        + "\n\n---\n\n".join(blocks)
    )
    return {"role": "system", "content": content}


def _run_tool_calls(tool_calls) -> list[dict]:
    """Execute each requested tool and return tool-result messages."""
    results = []
    for call in tool_calls:
        name = call.function.name
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        impl = tools.TOOL_IMPLS.get(name)
        if impl is None:
            output = f"Unknown tool: {name}"
        else:
            try:
                output = impl(args)
            except Exception as e:
                # Don't crash the request on a bad/missing argument — hand the
                # error back so the model can correct itself or apologise.
                output = f"Tool '{name}' failed: {e}"
        results.append(
            {"role": "tool", "tool_call_id": call.id, "name": name, "content": output}
        )
    return results


def stream_reply(session_id: str, user_message: str) -> Iterator[str]:
    """Handle one user turn; yield the assistant's reply as text deltas."""
    history = _sessions[session_id]
    history.append({"role": "user", "content": user_message})

    # Assemble the prompt for this turn (history is the source of truth;
    # the context message is ephemeral and not stored).
    context_msg = _build_context_message(user_message)
    base = [{"role": "system", "content": config.SYSTEM_PROMPT}]
    if context_msg:
        base.append(context_msg)
    messages = base + history

    # --- Tool-calling loop (non-streamed) until the model is ready to answer ---
    for _ in range(MAX_TOOL_ROUNDS):
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=messages,
            tools=tools.TOOL_SCHEMAS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            break
        # Record the assistant's tool request + the tool outputs.
        messages.append(msg.model_dump(exclude_none=True))
        history.append(msg.model_dump(exclude_none=True))
        tool_results = _run_tool_calls(msg.tool_calls)
        messages.extend(tool_results)
        history.extend(tool_results)

    # --- Stream the final answer ---
    stream = _client.chat.completions.create(
        model=config.CHAT_MODEL, messages=messages, stream=True
    )
    full = []
    for part in stream:
        delta = part.choices[0].delta.content
        if delta:
            full.append(delta)
            yield delta

    history.append({"role": "assistant", "content": "".join(full)})


def reset_session(session_id: str) -> None:
    _sessions.pop(session_id, None)
