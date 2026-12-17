import os

import pytest

from agent.memory import Memory
from agent.tools import Toolbox


@pytest.fixture
def tb(tmp_path):
    return Toolbox(tmp_path, Memory(tmp_path / ".agent" / "notes.json"))


def test_write_read_roundtrip(tb):
    assert tb.call("write_file", {"path": "a/b.txt", "content": "hi"})[1]
    assert tb.call("read_file", {"path": "a/b.txt"}) == ("hi", True)


def test_path_escape_blocked(tb):
    obs, ok = tb.call("read_file", {"path": "../../etc/passwd"})
    assert not ok and "escapes" in obs
    assert not tb.call("write_file", {"path": "/tmp/x.txt", "content": "x"})[1]


def test_run_python_and_secret_stripping(tb, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sekrit")
    obs, ok = tb.call("run_python", {"code": "import os; print(1+1, os.environ.get('ANTHROPIC_API_KEY'))"})
    assert ok and "2 None" in obs


def test_run_python_timeout(tb):
    obs, ok = tb.call("run_python", {"code": "while True: pass", "timeout": 1})
    assert not ok and "timed out" in obs


def test_unknown_tool_and_bad_args(tb):
    assert not tb.call("nope", {})[1]
    obs, ok = tb.call("read_file", {"wrong": 1})
    assert not ok and "Signature" in obs


def test_remember_persists(tmp_path):
    m = Memory(tmp_path / "n.json")
    Toolbox(tmp_path, m).call("remember", {"note": "fact"})
    assert Memory(tmp_path / "n.json").notes == ["fact"]


def test_unicode_survives_write_read_and_run(tb):
    text = "non\u2011breaking hyphen, \u201cquotes\u201d, \u2192 arrow"
    assert tb.call("write_file", {"path": "u.txt", "content": text})[1]
    assert tb.call("read_file", {"path": "u.txt"}) == (text, True)
    obs, ok = tb.call("run_python", {"code": "print('\\u2011 ok \\u2192')"})
    assert ok and "ok" in obs


def test_run_python_runs_saved_file(tb):
    tb.call("write_file", {"path": "hello.py", "content": "print('hi from file')"})
    obs, ok = tb.call("run_python", {"path": "hello.py"})
    assert ok and "hi from file" in obs
    assert not tb.call("run_python", {})[1]
    assert not tb.call("run_python", {"code": "1", "path": "hello.py"})[1]
    assert (tb.workspace / "hello.py").exists()  # saved file is not deleted after running


def test_search_result_parsers(tb):
    from bs4 import BeautifulSoup
    html = ('<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa">Title A</a>'
            '<a class="result__snippet">Snippet A</a></div>')
    out = tb._parse_ddg_html(BeautifulSoup(html, "html.parser"), 5)
    assert out == ["Title A\n  https://example.com/a\n  Snippet A"]
    lite = ('<table><tr><td><a class="result-link" href="https://example.org/b">Title B</a></td></tr>'
            '<tr><td class="result-snippet">Snippet B</td></tr></table>')
    out = tb._parse_ddg_lite(BeautifulSoup(lite, "html.parser"), 5)
    assert "https://example.org/b" in out[0] and out[0].endswith("Snippet B")


def test_agent_cannot_touch_its_own_bookkeeping_folder(tb):
    assert not tb.call("write_file", {"path": ".agent/notes.json", "content": "[]"})[1]
    assert not tb.call("read_file", {"path": ".agent/notes.json"})[1]
    assert not tb.call("run_python", {"path": ".agent/notes.json"})[1]
