"""End-to-end: HTTP API + agent loop + event stream, with a scripted LLM standing in for a provider."""
import base64
import json

import pytest
from fastapi.testclient import TestClient

import server


class FakeLLM:
    provider, model = "fake", "fake-1"

    def __init__(self, replies):
        self.replies = list(replies)

    def ensure_model(self):
        return self.model

    def complete(self, system, messages, max_tokens=1500, **kw):
        return self.replies.pop(0)


def act(action, **args):
    return json.dumps({"thought": "t", "action": action, "args": args})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WORKSPACE", tmp_path)
    return TestClient(server.app)


def kinds(client, run_id):
    out = []
    with client.stream("GET", f"/api/events/{run_id}") as s:
        for line in s.iter_lines():
            if line.startswith("data:") and line != "data: {}":
                out.append(json.loads(line[5:])["kind"])
    return out


def test_full_run_streams_events_and_lists_files(client, monkeypatch):
    replies = ["plan", act("write_file", path="a.txt", content="x"), act("finish", answer="ok"),
               '{"accepted": true, "reason": "ok"}']
    monkeypatch.setattr(server, "LLM", lambda *a, **k: FakeLLM(replies))
    run_id = client.post("/api/run", json={"goal": "g"}).json()["run_id"]
    ks = kinds(client, run_id)
    assert ks[0] == "model" and ks[-1] == "done" and "observation" in ks
    assert client.get("/api/files").json() == ["a.txt"]
    assert client.get("/api/file", params={"path": "a.txt"}).json()["content"] == "x"
    assert client.get("/api/file", params={"path": "../server.py"}).status_code == 404


def test_validation_error_and_empty_goal(client):
    assert client.post("/api/run", json={"max_steps": 5}).status_code == 422
    assert client.post("/api/run", json={"goal": "  "}).status_code == 400


def test_providers_endpoint(client):
    names = [p["name"] for p in client.get("/api/providers").json()]
    assert names[:2] == ["groq", "gemini"]


def test_password_gate(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "hunter2")
    assert client.get("/api/providers").status_code == 401
    ok = "Basic " + base64.b64encode(b"anyone:hunter2").decode()
    assert client.get("/api/providers", headers={"Authorization": ok}).status_code == 200
    bad = "Basic " + base64.b64encode(b"anyone:wrong").decode()
    assert client.get("/api/providers", headers={"Authorization": bad}).status_code == 401
