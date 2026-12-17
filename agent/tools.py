"""Tools the agent can call. File access is limited to the workspace folder."""
import os
import subprocess
import sys
import uuid
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup

UA = {"User-Agent": "Mozilla/5.0 (compatible; autonomous-agent/1.0)"}
MAX_OBS_CHARS = 5000


class ToolError(Exception):
    pass


def tool(signature, description):
    def deco(fn):
        fn._tool = (signature, description)
        return fn
    return deco


def clip(text, limit=MAX_OBS_CHARS):
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


class Toolbox:
    def __init__(self, workspace, memory):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.memory = memory
        self._tools = {n[5:]: getattr(self, n) for n in dir(self) if n.startswith("tool_")}

    def describe(self):
        return "\n".join(f"- {n}({fn._tool[0]}): {fn._tool[1]}" for n, fn in self._tools.items())

    def call(self, name, args):
        """Returns (observation_text, ok)."""
        fn = self._tools.get(name)
        if fn is None:
            return f"ERROR: unknown tool '{name}'. Available: {', '.join(self._tools)}, finish", False
        if not isinstance(args, dict):
            return "ERROR: args must be a JSON object", False
        try:
            return clip(fn(**args)), True
        except ToolError as e:
            return f"ERROR: {e}", False
        except TypeError as e:
            return f"ERROR: bad arguments ({e}). Signature: {name}({fn._tool[0]})", False
        except requests.RequestException as e:
            return f"ERROR: network failure: {e}", False
        except Exception as e:
            return f"ERROR: {type(e).__name__}: {e}", False

    def _user_path(self, path):
        """Like _safe, but also keeps the agent out of its own bookkeeping folder (.agent)."""
        p = self._safe(path)
        if ".agent" in p.relative_to(self.workspace).parts:
            raise ToolError("that folder is reserved")
        return p

    def _safe(self, path):
        p = (self.workspace / path).resolve()
        if p != self.workspace and self.workspace not in p.parents:
            raise ToolError("path escapes the workspace")
        return p

    @tool("query, max_results=5", "Search the web (DuckDuckGo). Returns title, URL, snippet per result.")
    def tool_web_search(self, query, max_results=5):
        n = int(max_results)
        blocked = False
        for url, parser in (("https://html.duckduckgo.com/html/", self._parse_ddg_html),
                            ("https://lite.duckduckgo.com/lite/", self._parse_ddg_lite)):
            r = requests.post(url, data={"q": query}, headers=UA, timeout=20)
            if r.status_code in (202, 403, 429) or "anomaly" in r.text.lower():
                blocked = True
                continue
            r.raise_for_status()
            out = parser(BeautifulSoup(r.text, "html.parser"), n)
            if out:
                return "\n".join(out)
        if blocked:
            raise ToolError("the search engine blocked this request (bot check). Retry with different wording, "
                            "or use fetch_url directly on a known site (e.g. en.wikipedia.org).")
        return "No results."

    @staticmethod
    def _clean_href(href):
        if "uddg=" in href:
            href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
        return "https:" + href if href.startswith("//") else href

    def _parse_ddg_html(self, soup, n):
        out = []
        for res in soup.select(".result")[:n]:
            a = res.select_one(".result__a")
            if not a:
                continue
            snip = res.select_one(".result__snippet")
            out.append(f"{a.get_text(strip=True)}\n  {self._clean_href(a.get('href', ''))}\n  "
                       f"{snip.get_text(' ', strip=True) if snip else ''}")
        return out

    def _parse_ddg_lite(self, soup, n):
        out = []
        for a in soup.select("a.result-link")[:n]:
            snip = a.find_parent("tr").find_next_sibling("tr") if a.find_parent("tr") else None
            text = snip.get_text(" ", strip=True) if snip else ""
            out.append(f"{a.get_text(strip=True)}\n  {self._clean_href(a.get('href', ''))}\n  {text}")
        return out

    @tool("url, max_chars=4000", "Fetch a web page and return its readable text.")
    def tool_fetch_url(self, url, max_chars=4000):
        if urlparse(url).scheme not in ("http", "https"):
            raise ToolError("only http/https URLs are allowed")
        r = requests.get(url, headers=UA, timeout=20)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for t in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            t.decompose()
        text = " ".join(soup.get_text(" ", strip=True).split())
        return text[: int(max_chars)] or "(page had no readable text)"

    @tool("path='.'", "List files in the workspace.")
    def tool_list_files(self, path="."):
        base = self._safe(path)
        if not base.exists():
            raise ToolError(f"{path} does not exist")
        rows = []
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(self.workspace)
            if p.is_file() and ".agent" not in rel.parts:
                rows.append(f"{rel}  ({p.stat().st_size} bytes)")
            if len(rows) >= 200:
                break
        return "\n".join(rows) or "(empty)"

    @tool("path", "Read a text file from the workspace.")
    def tool_read_file(self, path):
        p = self._user_path(path)
        if not p.is_file():
            raise ToolError(f"{path} is not a file")
        return p.read_text(encoding="utf-8", errors="replace")

    @tool("path, content", "Create or overwrite a file in the workspace.")
    def tool_write_file(self, path, content):
        p = self._user_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} chars to {path}"

    @tool("code=None, path=None, timeout=30",
          "Run Python in the workspace (cwd=workspace). Pass `code` (a source string) OR `path` (a .py file already in the workspace). Returns stdout/stderr.")
    def tool_run_python(self, code=None, path=None, timeout=30):
        if (code is None) == (path is None):
            raise ToolError("provide exactly one of `code` or `path`")
        scratch = self.workspace / ".agent" / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        if path is not None:
            script = self._user_path(path)
            if not script.is_file():
                raise ToolError(f"{path} is not a file")
            temp = False
        else:
            script = scratch / f"{uuid.uuid4().hex[:8]}.py"
            script.write_text(code, encoding="utf-8")
            temp = True
        env = {k: v for k, v in os.environ.items() if "KEY" not in k and "TOKEN" not in k and "SECRET" not in k}
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        try:
            r = subprocess.run(
                [sys.executable, str(script)], cwd=self.workspace, env=env,
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=min(int(timeout), 120),
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"code timed out after {timeout}s")
        finally:
            if temp:
                script.unlink(missing_ok=True)
        out = r.stdout + (f"\n[stderr]\n{r.stderr}" if r.stderr else "")
        return f"[exit {r.returncode}]\n{out}".strip()

    @tool("note", "Save a durable fact/lesson to persistent memory (kept across runs).")
    def tool_remember(self, note):
        self.memory.add_note(note)
        return "saved"
