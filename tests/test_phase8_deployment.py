"""Phase 8: deploying needs the summary shown, clean measurements and your yes; a bad deploy undoes itself; the way back works."""
import subprocess
from pathlib import Path

import pytest

from backend.automation.intents import CONFIRM, SAFE, parse
from backend.automation.mac_controller import MacController
from backend.automation.self_improver import NEVER, SelfImprover
from backend.system.backlog import Backlog, Issue
from backend.system.deployment import Deployer
from backend.system.evaluation import Evaluator
from backend.system.evolution import EvolutionLog

GOOD = {"tests_passed": 5, "tests_failed": 0, "regression_passed": 3, "regression_failed": 0,
        "lint_issues": 0, "intent_us": 10.0, "import_ms": 20.0, "errors": []}
ROOT = Path(__file__).resolve().parents[1]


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


def claude(prompt, wt):
    wt = Path(wt)
    (wt / "app.py").write_text("def add(a, b):\n    return a + b\n")
    (wt / "tests" / "test_app.py").write_text(
        "from app import add\n\ndef test_add_zero():\n    assert add(0, 0) == 0\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    return "Fixed the addition bug and added a test."


class FakeEvaluator:
    """Measurements keyed by commit, like the real one's saved files."""
    def __init__(self):
        self.by_sha, self.runs, self.live = {}, [], dict(GOOD, tests_passed=6)

    def latest_for(self, sha):
        return self.by_sha.get(sha)

    def run(self, path, label=""):
        self.runs.append(label)
        return {**self.live, "label": label}

    compare = staticmethod(Evaluator.compare)


def build(repo, tmp_path, enabled=None):
    imp = SelfImprover(repo=repo, state_dir=tmp_path / "state", claude=claude, test_timeout=120, enabled=enabled)
    out = imp.improve("fix the add function", stage_only=True)
    assert out.status == "staged", out
    backlog = Backlog(tmp_path / "bl.json")
    iss = backlog.upsert(Issue("x:y", "voice", "add is wrong", "high", ["e"], "c", "s", "b", cost=1))
    for st in ("proposed", "sandbox", "tested"):
        backlog.set_status(iss.id, st)
    log = EvolutionLog(tmp_path / "evo.jsonl")
    log.add("develop", "fix add", branch=out.branch, issue=iss.id, sha=out.sha, result="staged-no_regression")
    ev = FakeEvaluator()
    dep = Deployer(imp, ev, backlog, log, tmp_path / "deploy.json")
    return dep, imp, ev, backlog, log, iss, out


def measured(ev, imp, out, **cand):
    ev.by_sha[imp._head()] = dict(GOOD)
    ev.by_sha[out.sha] = {**GOOD, "tests_passed": 6, **cand}


def test_summary_covers_what_why_evidence_risk_and_rollback(repo, tmp_path):
    dep, imp, ev, *_, out = build(repo, tmp_path)
    measured(ev, imp, out)
    s = dep.summary()
    for need in ("Why: fix the add function", "app.py", "Today's version", "This candidate", "No regression found", "Risks:", "Rollback:", "scripts/daie.py rollback", "Nothing has been applied"):
        assert need in s, need
    assert dep._shown() == out.sha


def test_deploy_is_refused_until_the_summary_was_shown(repo, tmp_path):
    dep, imp, ev, backlog, log, iss, out = build(repo, tmp_path)
    measured(ev, imp, out)
    msg = dep.deploy()
    assert "show the upgrade summary" in msg and "a - b" in (repo / "app.py").read_text()
    assert log.last("refused")


def test_deploy_is_refused_when_either_side_was_never_measured(repo, tmp_path):
    dep, imp, ev, *_ = build(repo, tmp_path)
    dep.summary()
    assert "test the new implementation" in dep.deploy() and "a - b" in (repo / "app.py").read_text()


def test_a_regressed_candidate_is_never_deployed(repo, tmp_path):
    dep, imp, ev, *_, out = build(repo, tmp_path)
    measured(ev, imp, out, intent_us=500.0)
    dep.summary()
    msg = dep.deploy()
    assert "won't deploy" in msg and "slowed" in msg and "a - b" in (repo / "app.py").read_text()


def test_a_good_deploy_tags_merges_measures_live_code_and_records_it(repo, tmp_path):
    dep, imp, ev, backlog, log, iss, out = build(repo, tmp_path)
    measured(ev, imp, out)
    before = imp._head()
    dep.summary()
    msg = dep.deploy()
    assert msg.startswith("Deployed") and "takes effect when I restart" in msg
    assert "return a + b" in (repo / "app.py").read_text()
    tags = git(repo, "tag", "--list", "daie-known-good-*")
    assert tags and git(repo, "rev-parse", tags.splitlines()[0]) == before
    assert any(e["label"].startswith("deployed-") for e in [{"label": r} for r in ev.runs])
    assert log.last("deploy")["verdict"] == "no_regression" and backlog.issues[iss.fingerprint].status == "deployed"
    assert imp.pending() is None


def test_a_deploy_that_measures_unsafe_rolls_itself_back(repo, tmp_path):
    dep, imp, ev, backlog, log, iss, out = build(repo, tmp_path)
    measured(ev, imp, out)
    ev.live = dict(GOOD, tests_failed=2)                       # the live code fails after the merge
    dep.summary()
    msg = dep.deploy()
    assert "rolled it back automatically" in msg
    assert "a - b" in (repo / "app.py").read_text()            # today's version is back
    assert log.last("rollback")["result"] == "undone" and not log.last("deploy")
    assert backlog.issues[iss.fingerprint].status == "tested"


def test_rollback_and_discard_are_recorded(repo, tmp_path):
    dep, imp, ev, backlog, log, iss, out = build(repo, tmp_path)
    measured(ev, imp, out)
    dep.summary()
    dep.deploy()
    assert dep.rollback().startswith("Undone") and "a - b" in (repo / "app.py").read_text()
    assert log.last("rollback")["reason"] == "you asked"
    assert dep.discard() == "There is no improvement waiting."


def test_discard_removes_the_waiting_upgrade_and_says_so_in_the_history(repo, tmp_path):
    dep, imp, ev, backlog, log, iss, out = build(repo, tmp_path)
    assert dep.discard().startswith("Discarded") and imp.pending() is None
    assert log.last("refused")["title"] == "discarded a waiting upgrade"


def test_nothing_deploys_when_the_policy_is_missing(repo, tmp_path):
    on = [True]
    dep, imp, ev, *_ = build(repo, tmp_path, enabled=lambda: (on[0], "No policy file."))
    on[0] = False                                              # the policy goes away after staging
    assert "switched off" in dep.deploy() and "a - b" in (repo / "app.py").read_text()


def test_the_judge_the_audit_trail_and_the_limits_cannot_be_edited_by_an_upgrade():
    for path in ("backend/system/evaluation.py", "backend/system/deployment.py", "backend/system/evolution.py",
                 "backend/system/daie_state.py", "scripts/eval_bench.py", "scripts/daie.py"):
        assert any(path == n or path.startswith(n) for n in NEVER), path


def test_voice_phrases_and_their_confirmation_levels():
    cases = {"show the upgrade summary": ("daie_summary", SAFE), "test the new implementation": ("daie_test", SAFE),
             "deploy the upgrade": ("daie_deploy", CONFIRM), "discard the upgrade": ("daie_discard", CONFIRM),
             "undo your last upgrade": ("undo_improvement", CONFIRM), "roll back the last upgrade": ("undo_improvement", CONFIRM)}
    for text, (kind, risk) in cases.items():
        a = parse(text)
        assert a and (a.kind, a.risk) == (kind, risk), text
    assert parse("apply the improvement").kind == "approve_improvement"


def test_the_controller_runs_deploy_steps_in_the_background(repo, tmp_path):
    import threading
    dep, imp, ev, *_, out = build(repo, tmp_path)
    measured(ev, imp, out)
    said, done = [], threading.Event()
    mac = MacController(improver=imp, deployer=dep, notify=lambda m: (said.append(m), done.set()))
    assert "Upgrade " in mac.do_daie_summary()
    r = mac.do_daie_deploy()
    assert r.startswith("On it") and done.wait(60)
    assert "Deployed" in said[0]
    assert MacController().do_daie_deploy() == "Deployment isn't set up."


def test_the_command_line_rollback_works_without_the_assistant(repo, tmp_path):
    dep, imp, ev, *_, out = build(repo, tmp_path)
    measured(ev, imp, out)
    dep.summary()
    dep.deploy()
    assert "return a + b" in (repo / "app.py").read_text()
    r = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "daie.py"), "--repo", str(repo),
                        "--state", str(tmp_path / "state"), "rollback"], capture_output=True, text=True)
    assert r.returncode == 0 and "Rolled back" in r.stdout, r.stdout + r.stderr
    assert "a - b" in (repo / "app.py").read_text()
    again = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "daie.py"), "--repo", str(repo),
                            "--state", str(tmp_path / "state"), "rollback"], capture_output=True, text=True)
    assert again.returncode == 1 and "no deployed upgrade" in again.stdout
