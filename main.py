"""CLI: python main.py "your goal" """
import argparse
import json
import sys

from dotenv import load_dotenv

from agent import LLM, Agent


def show(kind, d):
    if kind == "plan":
        print("plan\n" + "\n".join("  " + l for l in d["plan"].splitlines()) + "\n")
    elif kind == "action":
        args = json.dumps(d["args"], ensure_ascii=False)
        print(f"[{d['step']:02}] {d['action']} {args[:110]}")
        if d.get("thought"):
            print(f"     {d['thought'][:160]}")
    elif kind == "observation":
        first = d["text"].strip().splitlines()[0] if d["text"].strip() else ""
        print(f"     {'->' if d['ok'] else 'x '} {first[:110]}")
    elif kind == "reflect":
        print("     reflect: " + d["text"][:160].replace("\n", " "))
    elif kind == "review":
        print(f"     review: {'accepted' if d['accepted'] else 'rejected'} - {d['reason'][:120]}")
    elif kind == "compact":
        print("     (context compacted)")
    elif kind == "error":
        print(f"     ! {d['error']}")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    p = argparse.ArgumentParser(description="Autonomous LLM agent")
    p.add_argument("goal", nargs="?", help="goal in plain English")
    p.add_argument("--goal-file", help="read the goal from a file")
    p.add_argument("--workspace", default="workspace", help="sandbox directory (default: ./workspace)")
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--provider", choices=["anthropic", "openai", "groq", "gemini"])
    p.add_argument("--model")
    p.add_argument("--list-models", action="store_true", help="list models your key can use and exit")
    a = p.parse_args()

    load_dotenv()
    try:
        llm = LLM(a.provider, a.model)
        if a.list_models:
            print("\n".join(llm.available_models()))
            return
    except Exception as e:
        sys.exit(f"error: {e}")

    goal = open(a.goal_file, encoding="utf-8").read().strip() if a.goal_file else a.goal
    if not goal:
        p.error("provide a goal or --goal-file")
    llm.ensure_model()

    print(f"goal: {goal}\nmodel: {llm.provider}/{llm.model}\n")
    result = Agent(llm, a.workspace, a.max_steps, on_event=show).run(goal)
    print(f"\n{'done' if result.success else 'incomplete'} in {result.steps} steps\n")
    print(result.answer)
    print(f"\nlog: {result.log_path}")
    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()
