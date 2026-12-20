"""Phase 6: a plan becomes a staged candidate that is measured and never applied by itself."""
import subprocess
from pathlib import Path

import pytest

from backend.automation.self_improver import SelfImprover
from backend.system.backlog import Backlog, Issue
from backend.system.daie_state import DaieSettings, Usage
from backend.system.development import Developer
from backend.system.evaluation import Evaluator
from backend.system.evolution import EvolutionLog
from backend.system.research import Option, Plan

GOOD = {"tests_passed": 5, "tests_failed": 0, "regression_passed": 3, "regression_failed": 0,
        "lint_issues": 0, "intent_us": 10.0, "import_ms": 20.0, "errors": []}


def git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "proj"
    (r / "tests").mkdir(parents=True)
    (r / "app.py").write_text("def add(a, b):\n    return a - b   # bug\n")
    (r / "tests" / "test_app.py").write_text("from app import add\n\ndef test_add_zero():\n    assert add(0, 0) == 0\n")
    git(r, "init", "-q", "-b", "main")
    git(r, "config", "user.email", "t@example.com")
    git(r, "config", "user.name", "T")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "init")
    return r


def fix_add(wt, prompt):
    (wt / "app.py").write_text("def add(a, b):\n    return a + b\n")
    (wt / "tests" / "test_app.py").write_text(
        "from app import add\n\ndef test_add_zero():\n    assert add(0, 0) == 0\n\ndef test_add():\n    assert add(2, 3) == 5\n")


def improver(repo, tmp_path, enabled=None):
    def claude(prompt, wt):
        fix_add(Path(wt), prompt)
        return "Fixed the addition bug and added a test."
    return SelfImprover(repo=repo, state_dir=tmp_path / "state", claude=claude, test_timeout=120, enabled=enabled)


def branches(repo):
    return git(repo, "branch", "--list", "self-improve/*")


# ---------------------------------------------------------------- stage-only mode of the improver
def test_staging_builds_and_tests_the_change_but_applies_nothing(repo, tmp_path):
    imp = improver(repo, tmp_path)
    head = git(repo, "rev-parse", "HEAD")
    out = imp.improve("fix the add function", stage_only=True)
    assert out.status == "staged", out
    assert git(repo, "rev-parse", "HEAD") == head and "a - b" in (repo / "app.py").read_text()
    pend = imp.pending()
    assert pend and pend["staged"] and pend["branch"] == out.branch and imp.worktree_for(out.branch).exists()
    assert "return a + b" in (imp.worktree_for(out.branch) / "app.py").read_text()


def test_a_staged_change_cannot_be_approved_the_old_way(repo, tmp_path):
    imp = improver(repo, tmp_path)
    imp.improve("fix the add function", stage_only=True)
    out = imp.approve()
    assert out.status == "held" and "deploy step" in out.message
    assert "a - b" in (repo / "app.py").read_text()
    merged = imp.approve(allow_staged=True)
    assert merged.status == "merged" and "return a + b" in (repo / "app.py").read_text()


def test_only_one_upgrade_waits_at_a_time(repo, tmp_path):
    imp = improver(repo, tmp_path)
    assert imp.improve("fix the add function", stage_only=True).status == "staged"
    again = imp.improve("fix it differently", stage_only=True)
    assert again.status == "held" and "already waiting" in again.message


def test_discard_removes_only_its_own_branch_and_worktree(repo, tmp_path):
    git(repo, "branch", "my-feature")
    imp = improver(repo, tmp_path)
    out = imp.improve("fix the add function", stage_only=True)
    wt = imp.worktree_for(out.branch)
    assert imp.discard().status == "discarded"
    assert not branches(repo) and not wt.exists() and imp.pending() is None
    assert "my-feature" in git(repo, "branch", "--list", "my-feature")
    assert imp.discard().status == "none"


def test_discard_refuses_a_branch_that_is_not_its_own(repo, tmp_path):
    imp = improver(repo, tmp_path)
    imp.state.mkdir(parents=True, exist_ok=True)
    (imp.state / "pending.json").write_text('{"branch": "main", "request": "x", "files": []}')
    assert imp.discard().status == "failed" and git(repo, "branch", "--list", "main")


# ---------------------------------------------------------------- the Developer pipeline
class FakeResearcher:
    def __init__(self, backlog):
        self.b = backlog
        self.planned = 0

    def find_issue(self, ref=""):
        return next((i for i in self.b.issues.values() if i.id == ref.upper()), None) if ref else None

    def for_issue(self, issue_id):
        return None

    def plan(self, ref="", topic=""):
        self.planned += 1
        i = self.find_issue(ref)
        return Plan("PLAN-001", i.id if i else "", "unsure speech", "now", "claude",
                    [Option("Raise input gain", "Increase the mic gain a little.", ["app.py"], "may clip", 1, 2, ["add test"])])


class FakeEvaluator:
    def __init__(self, candidate=None):
        self.candidate, self.runs = candidate or dict(GOOD), []

    def latest_for(self, sha):
        return None

    def run(self, path, label=""):
        self.runs.append(label)
        return {**GOOD, "label": label} if label == "baseline" else {**self.candidate, "label": label}

    compare = staticmethod(Evaluator.compare)


def build(repo, tmp_path, candidate=None, enabled=None, **settings):
    backlog = Backlog(tmp_path / "bl.json")
    iss = backlog.upsert(Issue("voice:unsure", "voice", "48% unsure", "high", ["46 of 96"], "quiet mic", "raise gain", "fewer", cost=2))
    backlog.set_status(iss.id, "proposed")
    st = DaieSettings(tmp_path / "set.json")
    for k, v in settings.items():
        st.set(k, v)
    ev = FakeEvaluator(candidate)
    imp = improver(repo, tmp_path, enabled)
    log = EvolutionLog(tmp_path / "evo.jsonl")
    dev = Developer(FakeResearcher(backlog), imp, ev, backlog, log, Usage(tmp_path / "use.json", st), st)
    return dev, imp, backlog, log, ev, iss


def test_a_good_candidate_is_staged_measured_and_recorded_but_not_applied(repo, tmp_path):
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path, candidate={**GOOD, "tests_passed": 6})
    head = git(repo, "rev-parse", "HEAD")
    r = dev.develop(iss.id)
    assert r.status == "staged" and r.verdict == "no_regression", r.message
    assert git(repo, "rev-parse", "HEAD") == head and "a - b" in (repo / "app.py").read_text()
    assert ev.runs[0] == "baseline" and ev.runs[1].startswith("cand-")
    assert backlog.issues[iss.fingerprint].status == "tested" and "No regression" in backlog.issues[iss.fingerprint].test_results
    rec = log.last("develop")
    assert rec["kind"] == "develop" and rec["result"] == "staged-no_regression" and rec["branch"] == r.branch
    assert "Nothing has been applied" in r.message and imp.pending()["staged"]


def test_an_unsafe_candidate_is_discarded_and_logged(repo, tmp_path):
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path, candidate={**GOOD, "regression_failed": 1})
    r = dev.develop(iss.id)
    assert r.status == "unsafe" and "discarded" in r.message
    assert imp.pending() is None and not branches(repo)
    assert backlog.issues[iss.fingerprint].status == "proposed"
    assert log.last("develop")["result"] == "staged-unsafe"


def test_a_regressed_candidate_stays_staged_but_is_not_called_tested(repo, tmp_path):
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path, candidate={**GOOD, "intent_us": 400.0})
    r = dev.develop(iss.id)
    assert r.status == "regressed" and "would not deploy" in r.message
    assert imp.pending() and backlog.issues[iss.fingerprint].status == "proposed"


def test_it_never_builds_on_a_broken_baseline(repo, tmp_path):
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path)
    ev.run = lambda path, label="": {**GOOD, "tests_failed": 2}
    r = dev.develop(iss.id)
    assert r.status == "refused" and "tests don't pass" in r.message and imp.pending() is None


def test_unattended_development_is_off_by_default_and_needs_level_three(repo, tmp_path):
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path)
    assert dev.develop(iss.id, user_initiated=False).status == "refused"
    (tmp_path / "b").mkdir()
    dev2, _, _, _, _, iss2 = build(repo, tmp_path / "b", level=3, auto_develop=True)
    assert dev2.develop(iss2.id, user_initiated=False).status == "staged"


def test_the_daily_development_allowance_is_enforced(repo, tmp_path):
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path)
    assert dev.develop(iss.id).status == "staged"
    imp.discard()
    again = dev.develop(iss.id)
    assert again.status == "refused" and "allowance" in again.message


def test_no_policy_means_no_development(repo, tmp_path):
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path, enabled=lambda: (False, "No policy file."))
    r = dev.develop(iss.id)
    assert r.status == "blocked" and not ev.runs and imp.pending() is None


def test_the_background_start_reports_back(repo, tmp_path):
    import threading
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path)
    done, got = threading.Event(), []
    assert dev.start(iss.id, lambda m: (got.append(m), done.set()))
    assert done.wait(60) and "Staged a candidate" in got[0] and not dev.busy


# ---------------------------------------------------------------- voice wiring
def test_develop_phrases_route_to_a_confirmed_action():
    from backend.automation.intents import CONFIRM, parse
    for text, ref in (("develop an improvement for your voice system", "your voice system"), ("develop iss-004", "iss-004"),
                      ("build the upgrade for iss 3", "iss 3")):
        a = parse(text)
        assert a and a.kind == "daie_develop" and a.risk == CONFIRM, text
    assert parse("develop iss-004").params["ref"] == "iss-004"
    for other in ("build me a website", "build a plan for my movie", "develop the upgrade for my garden"):
        got = parse(other)
        assert got is None or got.kind != "daie_develop", other


def test_the_controller_starts_development_and_a_stop_cancels_it(repo, tmp_path):
    import threading
    from backend.automation.mac_controller import MacController
    dev, imp, backlog, log, ev, iss = build(repo, tmp_path)
    said, done = [], threading.Event()
    mac = MacController(improver=imp, developer=dev, notify=lambda m: (said.append(m), done.set()))
    out = mac.do_daie_develop(iss.id)
    assert out.startswith("On it") and "Nothing will be applied" in out
    assert done.wait(60) and "Staged a candidate" in said[0]
    cancelled = []
    dev.cancel = lambda: cancelled.append(1)
    mac.do_emergency_stop()
    assert cancelled == [1]
    assert MacController(improver=imp).do_daie_develop("x") == "Staged development isn't set up."


def test_develop_is_refused_before_asking_when_the_policy_is_missing(repo, tmp_path):
    from backend.automation.intents import parse
    from backend.automation.mac_controller import MacController
    dev, imp, *_ = build(repo, tmp_path, enabled=lambda: (False, "No policy file."))
    msg = MacController(improver=imp, developer=dev).protected_reason(parse("develop iss-001"))
    assert msg and "switched off" in msg
