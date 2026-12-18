from evals import run_eval as ev


def test_checkers_pass_on_correct_output_and_fail_on_wrong(tmp_path):
    (tmp_path / "primes.txt").write_text("1229")
    assert ev.check_primes(tmp_path)
    (tmp_path / "primes.txt").write_text("1230")
    assert not ev.check_primes(tmp_path)

    (tmp_path / "result.txt").write_text("10! = 3628800, digit sum 27")
    assert ev.check_factorial(tmp_path)

    (tmp_path / "wordcount.txt").write_text("the: 3\nand: 2\ncat: 1\ndog: 1\nbird: 1")
    assert ev.check_wordcount(tmp_path)

    (tmp_path / "palindrome.py").write_text("def is_palindrome(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]\n")
    assert ev.check_palindrome(tmp_path)
    (tmp_path / "palindrome.py").write_text("def is_palindrome(s):\n    return True\n")
    assert not ev.check_palindrome(tmp_path)

    (tmp_path / "fizzbuzz.py").write_text("for i in range(1, 21):\n    print('FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else i)\n")
    assert ev.check_fizzbuzz(tmp_path)


def test_metrics_precision_and_recall():
    row = lambda claimed, truth: {"claimed": claimed, "truth": truth, "solvable": True, "steps": 4, "seconds": 10, "error": ""}
    rows = [row(True, True)] * 6 + [row(True, False)] * 2 + [row(False, True)] * 1 + [row(False, False)] * 1
    m = ev.metrics(rows)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (6, 2, 1, 1)
    assert m["precision"] == 6 / 8 and m["recall"] == 6 / 7


def test_metrics_handle_empty_cases():
    m = ev.metrics([{"claimed": False, "truth": False, "solvable": False, "steps": 3, "seconds": 5, "error": ""}])
    assert m["precision"] is None and m["recall"] is None and m["task_success_rate"] is None


def test_crashed_runs_are_excluded_from_precision_and_recall():
    ok = {"claimed": True, "truth": True, "solvable": True, "steps": 4, "seconds": 9, "error": ""}
    crash = {"claimed": False, "truth": False, "solvable": True, "steps": 0, "seconds": 1, "error": "429 rate limit"}
    m = ev.metrics([ok, ok, crash, crash, crash])
    assert (m["completed"], m["errors"], m["tn"]) == (2, 3, 0)
    assert m["precision"] == 1.0 and m["task_success_rate"] == 1.0
