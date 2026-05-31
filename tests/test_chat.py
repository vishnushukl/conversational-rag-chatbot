"""Tests for the agent loop in app.chat with a fully mocked OpenAI client.

We replace chat._client so no network calls happen. The fake client lets each
test script the sequence of completions the "model" returns, so we can drive
every branch: plain reply, single tool call, multi-round tools, and streaming.
"""
from types import SimpleNamespace

import pytest

from app import chat


# --- helpers to build fake OpenAI response objects -------------------------

def _tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _assistant_msg(content=None, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, role="assistant")
    # chat.py calls msg.model_dump(exclude_none=True)
    msg.model_dump = lambda exclude_none=True: {
        "role": "assistant",
        **({"content": content} if content is not None else {}),
        **({"tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in tool_calls]} if tool_calls else {}),
    }
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _stream(text):
    """Yield streaming chunks of `text`, char by char."""
    for ch in text:
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=ch))])
    # a trailing chunk with no content, as the API sometimes sends
    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))])


class FakeCompletions:
    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            # final streamed answer: next scripted item is a plain string
            text = self._scripted.pop(0)
            assert isinstance(text, str)
            return _stream(text)
        return self._scripted.pop(0)


class FakeClient:
    def __init__(self, scripted):
        self.chat = SimpleNamespace(completions=FakeCompletions(scripted))


@pytest.fixture(autouse=True)
def fresh_sessions():
    chat._sessions.clear()
    yield
    chat._sessions.clear()


@pytest.fixture
def no_rag(monkeypatch):
    """Default: no documents, so no context message is injected."""
    monkeypatch.setattr(chat.rag, "retrieve", lambda q, *a, **k: [])


# --- plain conversation (no tools) -----------------------------------------

def test_plain_reply_streams_and_stores_history(monkeypatch, no_rag):
    client = FakeClient([
        _assistant_msg(content=None, tool_calls=None),  # no tool calls -> break
        "Hello there!",                                  # streamed answer
    ])
    monkeypatch.setattr(chat, "_client", client)

    out = "".join(chat.stream_reply("s1", "hi"))
    assert out == "Hello there!"

    hist = chat._sessions["s1"]
    assert hist[0] == {"role": "user", "content": "hi"}
    assert hist[-1] == {"role": "assistant", "content": "Hello there!"}


def test_history_persists_across_turns(monkeypatch, no_rag):
    client = FakeClient([
        _assistant_msg(), "First.",
        _assistant_msg(), "Second.",
    ])
    monkeypatch.setattr(chat, "_client", client)

    "".join(chat.stream_reply("s2", "turn one"))
    "".join(chat.stream_reply("s2", "turn two"))

    hist = chat._sessions["s2"]
    contents = [m.get("content") for m in hist]
    assert "turn one" in contents and "turn two" in contents
    assert "First." in contents and "Second." in contents


# --- single tool call ------------------------------------------------------

def test_single_tool_call_executes_and_answers(monkeypatch, no_rag):
    client = FakeClient([
        _assistant_msg(tool_calls=[_tool_call("c1", "calculator", '{"expression": "6*7"}')]),
        _assistant_msg(content=None, tool_calls=None),  # second round: ready to answer
        "It's 42.",
    ])
    monkeypatch.setattr(chat, "_client", client)

    out = "".join(chat.stream_reply("s3", "what is 6*7?"))
    assert out == "It's 42."

    # A tool result message was recorded with the real calculator output.
    roles = [m.get("role") for m in chat._sessions["s3"]]
    assert "tool" in roles
    tool_msg = next(m for m in chat._sessions["s3"] if m.get("role") == "tool")
    assert tool_msg["content"] == "6*7 = 42"


def test_multi_round_tool_calls(monkeypatch, no_rag):
    client = FakeClient([
        _assistant_msg(tool_calls=[_tool_call("c1", "current_datetime", "{}")]),
        _assistant_msg(tool_calls=[_tool_call("c2", "calculator", '{"expression": "2+2"}')]),
        _assistant_msg(content=None, tool_calls=None),
        "Done with two tools.",
    ])
    monkeypatch.setattr(chat, "_client", client)

    out = "".join(chat.stream_reply("s4", "date then math"))
    assert out == "Done with two tools."
    tool_msgs = [m for m in chat._sessions["s4"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 2


def test_unknown_tool_is_handled(monkeypatch, no_rag):
    client = FakeClient([
        _assistant_msg(tool_calls=[_tool_call("c1", "nonexistent", "{}")]),
        _assistant_msg(content=None, tool_calls=None),
        "Handled.",
    ])
    monkeypatch.setattr(chat, "_client", client)
    "".join(chat.stream_reply("s5", "use missing tool"))
    tool_msg = next(m for m in chat._sessions["s5"] if m.get("role") == "tool")
    assert "Unknown tool" in tool_msg["content"]


def test_malformed_tool_arguments(monkeypatch, no_rag):
    # Bad JSON in arguments -> defaults to {} -> calculator gets no 'expression'.
    client = FakeClient([
        _assistant_msg(tool_calls=[_tool_call("c1", "calculator", "not json{")]),
        _assistant_msg(content=None, tool_calls=None),
        "ok",
    ])
    monkeypatch.setattr(chat, "_client", client)
    # Must NOT raise: a malformed tool call should be caught and reported back
    # to the model as a tool-result, not crash the whole request.
    out = "".join(chat.stream_reply("s6", "bad args"))
    assert out == "ok"
    tool_msg = next(m for m in chat._sessions["s6"] if m.get("role") == "tool")
    assert tool_msg["content"].startswith("Tool 'calculator' failed")


# --- RAG context injection -------------------------------------------------

def test_rag_context_injected(monkeypatch):
    monkeypatch.setattr(chat.rag, "retrieve", lambda q, *a, **k: [
        {"text": "Ava was founded in 2021.", "source": "about.txt", "distance": 0.1},
    ])
    client = FakeClient([_assistant_msg(), "Per your doc, 2021."])
    monkeypatch.setattr(chat, "_client", client)

    "".join(chat.stream_reply("s7", "when was it founded?"))

    # The first create() call should have received the CONTEXT system message.
    first_call_messages = client.chat.completions.calls[0]["messages"]
    system_contents = [m["content"] for m in first_call_messages if m["role"] == "system"]
    assert any("CONTEXT" in c and "2021" in c for c in system_contents)


def test_reset_session(monkeypatch, no_rag):
    client = FakeClient([_assistant_msg(), "hi"])
    monkeypatch.setattr(chat, "_client", client)
    "".join(chat.stream_reply("s8", "hello"))
    assert "s8" in chat._sessions
    chat.reset_session("s8")
    assert "s8" not in chat._sessions
