"""Loop mechanics tests. A scripted stand-in for the LLM is used ONLY here, so the
control flow can be verified offline; the real agent never uses canned replies."""
import json

from agent import Agent
from agent.core import parse_action


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, system, messages, max_tokens=1500, **kwargs):
        return self.replies.pop(0)


def act(action, **args):
    return json.dumps({"thought": "t", "action": action, "args": args})


ACCEPT = '{"accepted": true, "reason": "ok"}'


def test_parse_action_tolerates_prose_and_fences():
    text = 'Sure {not json} here:\n```json\n{"action": "x", "args": {"a": 1}}\n```'
    assert parse_action(text)["args"] == {"a": 1}


def test_happy_path(tmp_path):
    llm = Scripted(["plan", act("write_file", path="out.txt", content="hello"),
                    act("finish", answer="done"), ACCEPT])
    r = Agent(llm, tmp_path).run("make a file")
    assert r.success and r.steps == 2
    assert (tmp_path / "out.txt").read_text() == "hello"


def test_recovers_from_invalid_output(tmp_path):
    llm = Scripted(["plan", "I will think about it", act("finish", answer="ok"), ACCEPT])
    assert Agent(llm, tmp_path).run("g").success


def test_reviewer_rejection_forces_more_work(tmp_path):
    llm = Scripted(["plan", act("finish", answer="meh"), '{"accepted": false, "reason": "no file"}',
                    act("write_file", path="f.txt", content="x"), act("finish", answer="ok"), ACCEPT])
    r = Agent(llm, tmp_path).run("g")
    assert r.success and (tmp_path / "f.txt").exists()


def test_budget_exhaustion_reports_failure(tmp_path):
    llm = Scripted(["plan", act("list_files"), act("list_files"), "summary of progress"])
    r = Agent(llm, tmp_path, max_steps=2).run("g")
    assert not r.success and "budget" in r.answer


def test_error_streak_triggers_reflection(tmp_path):
    llm = Scripted(["plan", act("read_file", path="a"), act("read_file", path="b"),
                    "reflection text", act("finish", answer="gave up", success=False)])
    r = Agent(llm, tmp_path).run("g")
    assert not r.success and r.steps == 3


def test_context_compaction(tmp_path):
    ag = Agent(Scripted(["SUMMARY"]), tmp_path, max_context_chars=500)
    ag.mem.reset("g")
    ag.mem.turns = [("a" * 200, "o" * 200)] * 10
    ag._compact_if_needed()
    assert ag.mem.summary == "SUMMARY" and len(ag.mem.turns) == 4


def test_parse_action_accepts_near_misses():
    assert parse_action('{"tool": "list_files", "arguments": {"path": "."}}') == {
        "thought": "", "action": "list_files", "args": {"path": "."}}
    fin = parse_action('{"thought": "done", "answer": "all good"}')
    assert fin["action"] == "finish" and fin["args"]["answer"] == "all good"


def test_invalid_replies_only_abort_when_consecutive(tmp_path):
    replies = ["plan"] + ["junk"] * 3 + [act("list_files")] + ["junk"] * 3 + [act("list_files")] + ["junk"] * 3 \
        + [act("finish", answer="ok"), ACCEPT]
    r = Agent(Scripted(replies), tmp_path, max_steps=30).run("g")
    assert r.success


def test_five_consecutive_invalid_replies_abort(tmp_path):
    r = Agent(Scripted(["plan"] + ["junk"] * 5), tmp_path, max_steps=30).run("g")
    assert not r.success and "invalid" in r.answer


def test_empty_reply_is_not_stored_as_blank_turn(tmp_path):
    ag = Agent(Scripted(["plan", "", act("finish", answer="ok"), ACCEPT]), tmp_path)
    ag.run("g")
    assert all(a for a, _ in ag.mem.turns)


def test_cancel_stops_the_run(tmp_path):
    ag = Agent(Scripted(["plan", act("list_files")]), tmp_path)
    ag.on_event = lambda kind, d: ag.cancel() if kind == "observation" else None
    r = ag.run("g")
    assert not r.success and "Stopped" in r.answer


def test_parse_action_accepts_raw_newlines_in_strings():
    raw = '{"thought": "t", "action": "write_file", "args": {"path": "a.py", "content": "def f():\n    return 1\n"}}'
    raw = raw.replace("\\n", "\n")  # make the newlines literal, as models often emit them
    assert parse_action(raw)["args"]["content"].startswith("def f():")


def test_status_pings_reach_ui_but_not_the_log(tmp_path):
    seen = []
    llm = Scripted(["plan", act("list_files"), act("finish", answer="ok"), ACCEPT])
    r = Agent(llm, tmp_path, on_event=lambda k, d: seen.append(k)).run("g")
    assert "status" in seen
    assert "status" not in open(r.log_path, encoding="utf-8").read()
