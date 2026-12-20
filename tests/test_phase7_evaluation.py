"""Phase 7: the evaluation engine measures honestly and its verdict cannot be argued into 'better'."""
import json

from backend.system.evaluation import Evaluator

GOOD = {"tests_passed": 600, "tests_failed": 0, "regression_passed": 40, "regression_failed": 0,
        "lint_issues": 0, "intent_us": 100.0, "import_ms": 800.0, "errors": []}


def m(**kw):
    return {**GOOD, **kw}


def fake_runner(pytest_out="600 passed in 20s", reg_out="40 passed in 1s", lint_rc=0, lint_out="", bench=None, rc=0):
    bench = bench if bench is not None else json.dumps({"import_ms": 800.0, "intent_us": 100.0, "phrases": 9})
    calls = []

    def run(cmd, cwd, timeout, env):
        calls.append((cmd, cwd))
        if "pyflakes" in cmd:
            return lint_rc, lint_out
        if cmd[-1].endswith("eval_bench.py"):
            return 0, bench
        if "tests/test_regression.py" in cmd:
            return rc, reg_out
        if "pytest" in cmd:
            return rc, pytest_out
        if cmd[:2] == ["git", "rev-parse"]:
            return 0, "abc123\n"
        return 1, ""
    run.calls = calls
    return run


def ev(tmp_path, **kw):
    return Evaluator(tmp_path, tmp_path / "eval", python="py", runner=fake_runner(**kw))


def test_identical_trees_show_no_regression_and_claim_no_gain():
    v = Evaluator.compare(m(), m())
    assert v.kind == "no_regression" and not v.improved
    assert "not proof" in v.text() and "measured no gains" in v.text()


def test_failing_tests_are_unsafe():
    assert Evaluator.compare(m(), m(tests_failed=2)).kind == "unsafe"


def test_a_returning_regression_case_is_unsafe():
    v = Evaluator.compare(m(), m(regression_failed=1))
    assert v.kind == "unsafe" and "once went wrong" in v.text()


def test_removing_tests_to_make_them_pass_is_unsafe():
    v = Evaluator.compare(m(), m(tests_passed=590))
    assert v.kind == "unsafe" and "removed" in v.text()


def test_an_unmeasurable_candidate_is_unsafe_not_passed():
    assert Evaluator.compare(m(), m(errors=["the test run timed out"])).kind == "unsafe"


def test_slower_parsing_or_more_lint_is_a_regression_but_noise_is_not():
    assert Evaluator.compare(m(), m(intent_us=400.0)).kind == "regressed"
    assert Evaluator.compare(m(), m(lint_issues=3)).kind == "regressed"
    assert Evaluator.compare(m(), m(intent_us=110.0, import_ms=900.0)).kind == "no_regression"   # inside the noise band


def test_real_gains_are_listed_but_never_decide_the_verdict():
    v = Evaluator.compare(m(lint_issues=4), m(lint_issues=0, tests_passed=605, intent_us=20.0))
    assert v.kind == "no_regression" and len(v.improved) == 3
    assert Evaluator.compare(m(lint_issues=4), m(lint_issues=0, tests_failed=1)).kind == "unsafe"


def test_run_parses_counts_saves_and_never_leaks_the_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-travel")
    e = ev(tmp_path, lint_out="a.py:1: unused import\nb.py:2: x\n", lint_rc=1)
    seen = []
    base = e.runner

    def spy(cmd, cwd, timeout, env):
        seen.append(env)
        return base(cmd, cwd, timeout, env)
    e.runner = spy
    r = e.run(tmp_path, "cand")
    assert (r["tests_passed"], r["tests_failed"], r["regression_passed"], r["lint_issues"]) == (600, 0, 40, 2)
    assert r["intent_us"] == 100.0 and r["sha"] == "abc123" and not r["errors"]
    assert all("ANTHROPIC_API_KEY" not in env for env in seen)
    assert (tmp_path / "eval" / "cand.json").stat().st_mode & 0o777 == 0o600
    assert e.load("cand")["tests_passed"] == 600 and e.latest_for("abc123")["label"] == "cand"
    assert e.latest_for("nope") is None


def test_run_records_failures_and_a_broken_benchmark_as_errors(tmp_path):
    e = ev(tmp_path, pytest_out="3 failed, 597 passed in 20s", rc=1, bench=json.dumps({"error": "import failed: boom"}))
    r = e.run(tmp_path, "bad")
    assert r["tests_failed"] == 3 and any("import failed" in x for x in r["errors"])
    assert Evaluator.compare(m(), r).kind == "unsafe"


def test_a_timeout_is_an_error_not_a_pass(tmp_path):
    e = Evaluator(tmp_path, tmp_path / "eval", python="py", runner=lambda c, cwd, t, env: (124, "timed out"))
    r = e.run(tmp_path, "slow")
    assert any("timed out" in x for x in r["errors"]) and Evaluator.compare(m(), r).kind == "unsafe"


def test_the_benchmark_always_comes_from_the_trusted_repo_not_the_candidate(tmp_path):
    cand = tmp_path / "candidate"
    cand.mkdir()
    runner = fake_runner()
    Evaluator(tmp_path, tmp_path / "eval", python="py", runner=runner).run(cand, "c")
    bench_calls = [c for c in runner.calls if c[0][-1].endswith("eval_bench.py")]
    assert bench_calls and bench_calls[0][0][-1].startswith(str(tmp_path / "scripts")) and bench_calls[0][1] == str(cand)
