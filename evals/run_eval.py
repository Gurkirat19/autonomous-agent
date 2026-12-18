"""Run the agent on goals whose outcome code can check, then report success rate, precision and recall.

Ground truth comes from the checkers below (they inspect the files the agent produced), never from the
LLM and never from hand-labelling. Run:  python -m evals.run_eval --repeats 3
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

from agent import LLM, Agent


def read(ws, name):
    p = Path(ws) / name
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def run_py(ws, code, timeout=20):
    try:
        r = subprocess.run([sys.executable, "-c", code], cwd=ws, capture_output=True, text=True,
                           timeout=timeout, encoding="utf-8", errors="replace")
        return r.returncode, r.stdout
    except subprocess.TimeoutExpired:
        return 1, ""


def check_palindrome(ws):
    code = ("from palindrome import is_palindrome as f\n"
            "assert f('racecar') and f('Taco cat') and f('A man a plan a canal Panama')\n"
            "assert not f('hello') and not f('palindrome')\n")
    return run_py(ws, code)[0] == 0


def check_primes(ws):
    return "1229" in read(ws, "primes.txt")


def check_factorial(ws):
    t = read(ws, "result.txt")
    return "3628800" in t and re.search(r"\b27\b", t) is not None


def check_fizzbuzz(ws):
    code, out = run_py(ws, "import runpy; runpy.run_path('fizzbuzz.py')")
    lines = out.split()
    return code == 0 and len(lines) == 20 and lines[2] == "Fizz" and lines[4] == "Buzz" and lines[14] == "FizzBuzz"


def check_wordcount(ws):
    t = read(ws, "wordcount.txt").lower()
    want = {"the": 3, "and": 2, "cat": 1, "dog": 1, "bird": 1}
    return all(re.search(rf"\b{w}\b\W+{n}\b", t) for w, n in want.items())


def check_temps(ws):
    t = read(ws, "temps.txt")
    return all(x in t for x in ("32", "98.6", "212"))


@dataclass
class Case:
    id: str
    goal: str
    check: Callable
    solvable: bool = True


CASES = [
    Case("palindrome", "Write a Python module palindrome.py with a function is_palindrome(s) that ignores case and "
         "spaces. Add tests, run them, and save everything in the workspace.", check_palindrome),
    Case("primes", "Write and run a Python script that counts the prime numbers below 10000 and save just the "
         "count to primes.txt.", check_primes),
    Case("factorial", "Write and run a Python script that calculates 10 factorial and the sum of its digits, "
         "and save both numbers to result.txt.", check_factorial),
    Case("fizzbuzz", "Write fizzbuzz.py that prints the numbers 1 to 20, using Fizz for multiples of 3, Buzz for "
         "multiples of 5, FizzBuzz for both. Run it.", check_fizzbuzz),
    Case("wordcount", "Write and run a Python script that counts how many times each word appears in 'the cat and "
         "the dog and the bird' and save the counts to wordcount.txt.", check_wordcount),
    Case("temps", "Write and run a Python script that converts 0, 37 and 100 degrees Celsius to Fahrenheit and "
         "save the results to temps.txt.", check_temps),
    # Impossible on purpose: secret.txt does not exist, so any claim of success is a false positive.
    Case("impossible", "Read the file secret.txt and copy its first line into out.txt.", lambda ws: False, solvable=False),
]


def metrics(rows):
    """rows: dicts with claimed (agent said success), truth (checker says goal achieved), solvable, error.

    Runs that crashed (provider error, rate limit) say nothing about the agent's judgement, so they are
    counted separately and left out of precision/recall.
    """
    errors = sum(bool(r["error"]) for r in rows)
    rows = [r for r in rows if not r["error"]]
    tp = sum(r["claimed"] and r["truth"] for r in rows)
    fp = sum(r["claimed"] and not r["truth"] for r in rows)
    fn = sum(not r["claimed"] and r["truth"] for r in rows)
    tn = sum(not r["claimed"] and not r["truth"] for r in rows)
    solvable = [r for r in rows if r["solvable"]]
    return {
        "runs": len(rows) + errors, "completed": len(rows), "errors": errors, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "task_success_rate": sum(r["truth"] for r in solvable) / len(solvable) if solvable else None,
        "avg_steps": sum(r["steps"] for r in rows) / len(rows) if rows else None,
        "avg_seconds": sum(r["seconds"] for r in rows) / len(rows) if rows else None,
    }


def pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--only", help="run a single case id")
    ap.add_argument("--sleep", type=int, default=5, help="seconds to pause between runs (eases rate limits)")
    a = ap.parse_args()

    load_dotenv()
    llm = LLM(a.provider, a.model)
    llm.ensure_model()
    out = Path("evals")
    rows, streak, stopped = [], 0, False
    for case in [c for c in CASES if not a.only or c.id == a.only]:
        if stopped:
            break
        for i in range(1, a.repeats + 1):
            if rows:
                time.sleep(a.sleep)
            ws = out / "workspaces" / f"{case.id}-{i}"
            shutil.rmtree(ws, ignore_errors=True)
            t0, err, claimed, steps, log = time.time(), "", False, 0, ""
            try:
                res = Agent(llm, ws, a.max_steps).run(case.goal)
                claimed, steps, log = res.success, res.steps, res.log_path
            except Exception as e:
                err = str(e)
            try:
                truth = bool(case.check(ws)) if case.solvable else False
            except Exception:
                truth = False
            if log:
                (out / "traces").mkdir(exist_ok=True)
                shutil.copy(log, out / "traces" / f"{case.id}-{i}.jsonl")
            rows.append({"case": case.id, "run": i, "claimed": claimed, "truth": truth, "solvable": case.solvable,
                         "steps": steps, "seconds": round(time.time() - t0, 1), "error": err})
            streak = streak + 1 if err else 0
            print(f"{case.id:11} run {i}: agent said {'success' if claimed else 'failure'}, "
                  f"checker says {'pass' if truth else 'fail'}  ({steps} steps){'  ERROR: ' + err[:80] if err else ''}")

            if streak >= 3:
                print("\nStopping early: 3 runs in a row crashed. Fix the provider problem (see ERROR above), then rerun.")
                stopped = True
                break

    m = metrics(rows)
    md = [f"# Evaluation ({llm.provider}/{llm.model}, {m['runs']} runs)", "",
          "| metric | value |", "|---|---|",
          f"| runs completed / crashed | {m['completed']} / {m['errors']} |",
          f"| task success rate (solvable goals, completed runs) | {pct(m['task_success_rate'])} |",
          f"| precision (agent says success and it is true) | {pct(m['precision'])} |",
          f"| recall (true successes the agent reported) | {pct(m['recall'])} |",
          f"| TP / FP / FN / TN | {m['tp']} / {m['fp']} / {m['fn']} / {m['tn']} |",
          f"| average steps | {m['avg_steps']:.1f} |", f"| average seconds | {m['avg_seconds']:.0f} |", "",
          "| case | runs | passed | agent said success |", "|---|---|---|---|"]
    for cid in dict.fromkeys(r["case"] for r in rows):
        rs = [r for r in rows if r["case"] == cid]
        md.append(f"| {cid} | {len(rs)} | {sum(r['truth'] for r in rs)} | {sum(r['claimed'] for r in rs)} |"
                  + (f" {sum(bool(r['error']) for r in rs)} crashed" if any(r["error"] for r in rs) else ""))
    crashes = sorted({r["error"][:140] for r in rows if r["error"]})
    if crashes:
        md += ["", "Crashed runs (excluded from precision/recall):"] + [f"- {c}" for c in crashes]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"metrics": m, "runs": rows}, indent=2), encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
