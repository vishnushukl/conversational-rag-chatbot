"""Tests for the agent tools: calculator, datetime, web search, dispatch."""
import pytest

from app import tools


# --- calculator: happy paths + edge cases ---------------------------------

@pytest.mark.parametrize("expr,expected", [
    ("2+3", "2+3 = 5"),
    ("(120*1.08)/3", "(120*1.08)/3 = 43.20000000000001"),
    ("2**10", "2**10 = 1024"),
    ("10 % 3", "10 % 3 = 1"),
    ("-5 + 2", "-5 + 2 = -3"),
    ("+7", "+7 = 7"),
])
def test_calculator_valid(expr, expected):
    assert tools.calculator(expr) == expected


@pytest.mark.parametrize("expr", [
    "1/0",                 # division by zero
    "__import__('os')",    # code injection attempt
    "open('x')",           # function call attempt
    "1 + 'a'",             # type error
    "import os",           # not an expression
    "",                    # empty
    "os",                  # bare name (no globals leak)
    "eval('2')",           # nested eval attempt
])
def test_calculator_rejects_bad_input(expr):
    out = tools.calculator(expr)
    assert out.startswith("Could not evaluate")


# --- datetime --------------------------------------------------------------

def test_current_datetime_format():
    assert tools.current_datetime().startswith("Current date/time (UTC):")


# --- dispatch registry -----------------------------------------------------

def test_tool_registry_matches_schemas():
    schema_names = {s["function"]["name"] for s in tools.TOOL_SCHEMAS}
    assert schema_names == set(tools.TOOL_IMPLS)


def test_dispatch_calculator():
    assert tools.TOOL_IMPLS["calculator"]({"expression": "6*7"}) == "6*7 = 42"


def test_dispatch_datetime_ignores_args():
    assert tools.TOOL_IMPLS["current_datetime"]({}).startswith("Current date/time (UTC):")


# --- web search (mocked network) ------------------------------------------

class _FakeDDGS:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def text(self, query, max_results=5):
        return [
            {"title": "Python", "body": "A language", "href": "http://py.org"},
            {"title": "FastAPI", "body": "A framework", "href": "http://fastapi.com"},
        ]


def test_web_search_formats_results(monkeypatch):
    monkeypatch.setattr(tools, "DDGS", _FakeDDGS)
    out = tools.web_search("python")
    assert "Python" in out and "http://py.org" in out and "FastAPI" in out


def test_web_search_no_results(monkeypatch):
    class EmptyDDGS(_FakeDDGS):
        def text(self, *a, **k): return []
    monkeypatch.setattr(tools, "DDGS", EmptyDDGS)
    assert tools.web_search("zzz") == "No results found."


def test_web_search_handles_exception(monkeypatch):
    class BoomDDGS(_FakeDDGS):
        def text(self, *a, **k): raise RuntimeError("rate limited")
    monkeypatch.setattr(tools, "DDGS", BoomDDGS)
    assert tools.web_search("x").startswith("Web search failed")
