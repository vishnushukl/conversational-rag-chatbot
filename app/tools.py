"""Tools the chatbot can call on its own.

Each tool has an OpenAI function schema (in TOOL_SCHEMAS) and a Python
implementation (in TOOL_IMPLS). The model decides when to call them.
"""
from __future__ import annotations

import ast
import operator
from datetime import datetime, timezone

from ddgs import DDGS


# --- Tool 1: Web search -----------------------------------------------------

def web_search(query: str, max_results: int = 5) -> str:
    """Search the web with DuckDuckGo (no API key required)."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:  # network / rate limit
        return f"Web search failed: {e}"

    if not results:
        return "No results found."
    lines = []
    for r in results:
        title = r.get("title", "")
        body = r.get("body", "")
        href = r.get("href", "")
        lines.append(f"- {title}\n  {body}\n  ({href})")
    return "\n".join(lines)


# --- Tool 2: Calculator (safe arithmetic) -----------------------------------

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed.")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported expression.")


def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return f"{expression} = {result}"
    except Exception:
        return f"Could not evaluate '{expression}'. Use basic arithmetic like (2+3)*4."


# --- Tool 3: Current date / time --------------------------------------------

def current_datetime(_: str = "") -> str:
    """Return the current UTC date and time."""
    now = datetime.now(timezone.utc)
    return now.strftime("Current date/time (UTC): %A, %d %B %Y, %H:%M:%S")


# --- Registry ---------------------------------------------------------------

TOOL_IMPLS = {
    "web_search": lambda args: web_search(args["query"]),
    "calculator": lambda args: calculator(args["expression"]),
    "current_datetime": lambda args: current_datetime(),
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or factual information you don't "
            "already know. Use for recent events, prices, news, or anything time-sensitive.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a basic arithmetic expression "
            "(+, -, *, /, **, %). Use whenever the user needs a calculation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, e.g. '(120*1.08)/3'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_datetime",
            "description": "Get the current date and time (UTC). Use when the user asks "
            "what day/time it is or needs the current date.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
