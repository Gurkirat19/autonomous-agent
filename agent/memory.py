"""Working memory (conversation turns + summary) and persistent notes across runs."""
import json
from pathlib import Path


class Memory:
    def __init__(self, notes_path):
        self.notes_path = Path(notes_path)
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        self.notes = self._load()
        self.goal = ""
        self.plan = ""
        self.summary = ""
        self.turns = []  # (assistant_text, observation_text)

    def _load(self):
        try:
            return json.loads(self.notes_path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def reset(self, goal):
        self.goal, self.plan, self.summary, self.turns = goal, "", "", []

    def add(self, assistant_text, observation):
        self.turns.append((assistant_text, observation))

    def add_note(self, note):
        note = note.strip()
        if note and note not in self.notes:
            self.notes.append(note)
            self.notes_path.write_text(json.dumps(self.notes, indent=2, ensure_ascii=False), encoding="utf-8")

    def size(self):
        return len(self.goal) + len(self.plan) + len(self.summary) + sum(
            len(a) + len(o) for a, o in self.turns
        )

    def messages(self):
        head = f"GOAL:\n{self.goal}\n\nPLAN:\n{self.plan}\n"
        if self.notes:
            head += "\nPERSISTENT NOTES (saved by you, available across runs):\n"
            head += "\n".join(f"- {n}" for n in self.notes) + "\n"
        if self.summary:
            head += f"\nSUMMARY OF EARLIER STEPS:\n{self.summary}\n"
        if not self.turns:
            head += "\nBegin. Choose your first action."
        msgs = [{"role": "user", "content": head}]
        for a, o in self.turns:
            msgs.append({"role": "assistant", "content": a})
            msgs.append({"role": "user", "content": "OBSERVATION:\n" + o})
        return msgs
