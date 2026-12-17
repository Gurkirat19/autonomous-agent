"""The agent loop: plan once, then think -> act -> observe until done.

The model decides every step. This file only runs the loop and enforces the limits.
"""
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .memory import Memory
from .tools import Toolbox, clip

SYSTEM = """You are an autonomous agent. You are given a goal and work toward it on your own: observe the results of your actions, reason about them, and choose the next action. No human will answer questions, so make sensible assumptions and state them.

Tools:
{tools}
- finish(answer, success=true): end the run. Use when the goal is met, or truly impossible (success=false, explain why). Put the full result in `answer` and name any files you created.

Reply with EXACTLY ONE JSON object and nothing else:
{"thought": "<what you learned and why this is the next step>", "action": "<tool name>", "args": {<arguments>}}

Rules:
- One action per turn. Prefer small, verifiable steps.
- Verify, don't assume: read files back, run code, cross-check sources.
- Never repeat a failed action unchanged; change the approach.
- Only claim what your observations support. Cite URLs for web facts.
- Save deliverables as workspace files, then reference them in `answer`.
- Inside the JSON, escape newlines as \n and quotes as \" (especially when writing code into `content`).
- Be economical: you have a limited step budget."""

PLANNER = """You are the planning module of an autonomous agent. Given a goal, produce a short plan in plain text:
1. Restated goal (one line, with any assumptions)
2. Success criteria (2-4 checkable bullets)
3. Numbered steps (3-7), noting which tools you expect to use
Be concrete and brief."""

REFLECTOR = """You are the reflection module of an autonomous agent. Review the recent steps against the goal and plan. In under 120 words: what progress has been made, what mistakes or dead ends occurred, and what the next 2-3 steps should be (change strategy if stuck)."""

REVIEWER = """You are a strict reviewer for an autonomous agent. Decide whether the final answer actually satisfies the goal and success criteria, based on the evidence in the transcript and workspace files. Reject answers that are unsupported, incomplete, or claim work that was not done.
Reply with ONLY a JSON object: {"accepted": true|false, "reason": "<one or two sentences>"}"""

SUMMARIZER = """Compress the agent's earlier steps into a dense summary. Preserve: facts learned (with URLs), files created, what worked, what failed and why, and current progress. Omit chatter. Under 300 words."""

MAX_REJECTIONS = 2
KEEP_TURNS = 4


def extract_json(text):
    """Return the first decodable JSON object found in text."""
    dec = json.JSONDecoder(strict=False)  # tolerate raw newlines/tabs inside strings (common in code)
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError("no JSON object found")


def parse_action(text):
    """Parse the model's reply into {"thought", "action", "args"}, accepting common near-misses."""
    obj = extract_json(text)
    action = next((obj[k] for k in ("action", "tool", "name") if isinstance(obj.get(k), str)), None)
    args = next((obj[k] for k in ("args", "arguments", "parameters", "input") if isinstance(obj.get(k), dict)), None)
    if action is None and "answer" in obj:  # a finish call without the wrapper
        action, args = "finish", {"answer": obj["answer"], "success": obj.get("success", True)}
    if action is None:
        raise ValueError("missing string field 'action'")
    if args is None:
        raw = next((obj[k] for k in ("args", "arguments", "parameters", "input") if k in obj), {})
        if not isinstance(raw, dict):
            raise ValueError("'args' must be an object")
        args = raw
    return {"thought": str(obj.get("thought", "")), "action": action, "args": args}


@dataclass
class Result:
    success: bool
    answer: str
    steps: int
    log_path: str


class Agent:
    def __init__(self, llm, workspace="workspace", max_steps=25, reflect_every=6,
                 max_context_chars=24000, on_event=None):
        self.llm = llm
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.max_steps = max_steps
        self.reflect_every = reflect_every
        self.max_context_chars = max_context_chars
        self.on_event = on_event
        self.mem = Memory(self.workspace / ".agent" / "notes.json")
        self.tools = Toolbox(self.workspace, self.mem)
        self._log = None
        self._cancel = threading.Event()
        self.llm.on_wait = lambda s: self._emit("status", text=f"Rate limited, waiting {s}s")

    def cancel(self):
        """Ask a running agent to stop after its current step."""
        self._cancel.set()

    def run(self, goal):
        self._cancel.clear()
        runs = self.workspace / ".agent" / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        log_path = runs / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self._log = log_path.open("a", encoding="utf-8")
        try:
            return self._run(goal, str(log_path))
        finally:
            self._log.close()

    def _run(self, goal, log_path):
        self.mem.reset(goal)
        self._emit("goal", goal=goal)
        self._emit("status", text="Planning")
        notes = "\n".join(f"- {n}" for n in self.mem.notes) or "(none)"
        self.mem.plan = self._ask(PLANNER, f"GOAL:\n{goal}\n\nTools:\n{self.tools.describe()}\n\nSaved notes:\n{notes}")
        self._emit("plan", plan=self.mem.plan)

        system = SYSTEM.replace("{tools}", self.tools.describe())
        format_errors = fail_streak = rejections = 0
        recent = []

        for step in range(1, self.max_steps + 1):
            if self._cancel.is_set():
                return self._done(False, "Stopped by user.", step - 1, log_path)
            self._compact_if_needed()
            self._emit("status", text="Thinking")
            raw = self.llm.complete(system, self.mem.messages(), max_tokens=4000, json_mode=True)
            try:
                act = parse_action(raw)
            except ValueError as e:
                format_errors += 1
                self._emit("error", step=step, error=f"invalid response: {e}")
                self.mem.add(clip(raw, 500) or "(empty response)", f"Invalid response: {e}. Reply with exactly one JSON object like "
                             '{"thought": "...", "action": "tool_name", "args": {...}}; to end, use action "finish" with args {"answer": "..."}.')
                if format_errors >= 5:
                    return self._done(False, "Aborted: model repeatedly returned invalid output.", step, log_path)
                continue

            format_errors = 0  # only consecutive bad replies count
            name, args = act["action"], act["args"]
            self._emit("action", step=step, thought=act.get("thought", ""), action=name, args=args)

            if name == "finish":
                answer, success = str(args.get("answer", "")), bool(args.get("success", True))
                if success and rejections < MAX_REJECTIONS:
                    ok, reason = self._review(answer)
                    self._emit("review", accepted=ok, reason=reason)
                    if not ok:
                        rejections += 1
                        self.mem.add(json.dumps(act, ensure_ascii=False),
                                     f"[reviewer] Answer rejected: {reason}\nAddress this, then finish again.")
                        continue
                return self._done(success, answer, step, log_path)

            self._emit("status", text=f"Running {name}")
            obs, ok = self.tools.call(name, args)
            fail_streak = 0 if ok else fail_streak + 1

            key = json.dumps([name, args], sort_keys=True)
            recent.append(key)
            if recent[-3:].count(key) == 3:
                obs += "\n[system] You have repeated this exact action 3 times. Change your approach."

            left = self.max_steps - step
            if left == 2:
                obs += "\n[system] 2 steps left. Wrap up and call finish with what you have."

            if step % self.reflect_every == 0 or fail_streak >= 2:
                self._emit("status", text="Reflecting")
                reflection = self._ask(REFLECTOR, self._context_for_review(extra=obs))
                obs += f"\n\n[reflection] {reflection}"
                self._emit("reflect", text=reflection)
                fail_streak = 0

            self._emit("observation", step=step, ok=ok, text=obs)
            self.mem.add(json.dumps(act, ensure_ascii=False), obs)

        summary = self._ask(
            "Summarize what the agent achieved toward its goal, what is incomplete, and where results are saved. Be honest and brief.",
            self._context_for_review(),
        )
        return self._done(False, f"Step budget exhausted. {summary}", self.max_steps, log_path)

    def _ask(self, system, prompt, max_tokens=1000):
        return self.llm.complete(system, [{"role": "user", "content": prompt}], max_tokens).strip()

    def _context_for_review(self, extra=""):
        lines = [f"GOAL:\n{self.mem.goal}\n\nPLAN:\n{self.mem.plan}"]
        if self.mem.summary:
            lines.append(f"EARLIER SUMMARY:\n{self.mem.summary}")
        lines.append("RECENT STEPS:")
        for a, o in self.mem.turns[-8:]:
            lines.append(f"> {clip(a, 400)}\n  -> {clip(o, 600)}")
        if extra:
            lines.append(f"LATEST OBSERVATION:\n{clip(extra, 800)}")
        lines.append("WORKSPACE FILES:\n" + self.tools.call("list_files", {})[0])
        return "\n".join(lines)

    def _review(self, answer):
        self._emit("status", text="Reviewing the answer")
        prompt = self._context_for_review() + f"\n\nFINAL ANSWER:\n{clip(answer, 2500)}"
        try:
            verdict = extract_json(self._ask(REVIEWER, prompt, 400))
            return bool(verdict.get("accepted", True)), str(verdict.get("reason", ""))
        except ValueError:
            return True, "reviewer output unparseable; accepted"

    def _compact_if_needed(self):
        if self.mem.size() <= self.max_context_chars or len(self.mem.turns) <= KEEP_TURNS + 1:
            return
        old, keep = self.mem.turns[:-KEEP_TURNS], self.mem.turns[-KEEP_TURNS:]
        body = "\n".join(f"> {clip(a, 500)}\n  -> {clip(o, 800)}" for a, o in old)
        prior = f"PREVIOUS SUMMARY:\n{self.mem.summary}\n\n" if self.mem.summary else ""
        self._emit("status", text="Summarizing earlier steps")
        self.mem.summary = self._ask(SUMMARIZER, f"{prior}STEPS TO COMPRESS:\n{body}", 700)
        self.mem.turns = keep
        self._emit("compact", summary=self.mem.summary)

    def _done(self, success, answer, steps, log_path):
        self._emit("done", success=success, steps=steps, answer=answer)
        return Result(success, answer, steps, log_path)

    def _emit(self, kind, **data):
        if self._log and kind != "status":  # status pings are for the UI only
            self._log.write(json.dumps({"t": time.time(), "kind": kind, **data}, ensure_ascii=False) + "\n")
            self._log.flush()
        if self.on_event:
            self.on_event(kind, data)
