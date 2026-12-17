"""Web UI backend: python server.py  ->  http://localhost:8000"""
import base64
import json
import os
import queue
import secrets
import threading
import uuid
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import LLM, Agent
from agent.llm import provider_status

load_dotenv()
WORKSPACE = Path("workspace").resolve()
DIST = Path(__file__).parent / "ui" / "dist"
app = FastAPI()


@app.middleware("http")
async def password_gate(request, call_next):
    """If APP_PASSWORD is set, ask for it (browser's basic-auth prompt). Use this when deployed:
    the agent can run code and spend your API credits, so don't leave it open."""
    password = os.getenv("APP_PASSWORD")
    if password:
        try:
            given = base64.b64decode(request.headers.get("authorization", "")[6:]).decode().partition(":")[2]
        except Exception:
            given = ""
        if not secrets.compare_digest(given.encode(), password.encode()):
            return Response("Password required", 401, {"WWW-Authenticate": 'Basic realm="agent"'})
    return await call_next(request)

runs = {}  # run_id -> queue of events
busy = threading.Lock()
current = {"agent": None}


class RunRequest(BaseModel):
    goal: str
    max_steps: int = 25
    provider: str | None = None
    model: str | None = None


@app.get("/api/providers")
def providers():
    return provider_status()


@app.post("/api/run")
def start(req: RunRequest):
    if not req.goal.strip():
        raise HTTPException(400, "goal is empty")
    try:
        llm = LLM(req.provider or None, (req.model or '').strip() or None)
    except Exception as e:
        raise HTTPException(500, str(e))
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "a run is already in progress")
    run_id, q = uuid.uuid4().hex[:8], queue.Queue()
    runs[run_id] = q

    def work():
        try:
            llm.ensure_model()
            q.put({"kind": "model", "text": f"{llm.provider}/{llm.model}"})
            agent = Agent(llm, WORKSPACE, req.max_steps, on_event=lambda k, d: q.put({"kind": k, **d}))
            current["agent"] = agent
            agent.run(req.goal)
        except Exception as e:
            q.put({"kind": "fatal", "error": str(e)})
        finally:
            current["agent"] = None
            q.put(None)
            busy.release()

    threading.Thread(target=work, daemon=True).start()
    return {"run_id": run_id}


@app.post("/api/stop")
def stop():
    agent = current["agent"]
    if agent is None:
        return {"stopped": False}
    agent.cancel()
    return {"stopped": True}


@app.get("/api/events/{run_id}")
def events(run_id: str):
    q = runs.get(run_id)
    if q is None:
        raise HTTPException(404)

    def stream():
        while True:
            ev = q.get()
            if ev is None:
                runs.pop(run_id, None)
                yield "event: end\ndata: {}\n\n"
                return
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/api/files")
def files():
    return [str(p.relative_to(WORKSPACE)) for p in sorted(WORKSPACE.rglob("*"))
            if p.is_file() and ".agent" not in p.relative_to(WORKSPACE).parts]


@app.get("/api/file")
def file(path: str):
    p = (WORKSPACE / path).resolve()
    if WORKSPACE not in p.parents or not p.is_file():
        raise HTTPException(404)
    return {"path": path, "content": p.read_text(encoding="utf-8", errors="replace")}


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(DIST / "index.html")

if __name__ == "__main__":
    WORKSPACE.mkdir(exist_ok=True)
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
