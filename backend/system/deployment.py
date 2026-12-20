"""Phase 8: the only road from a staged candidate to your running code, and the road back.

Rules this module enforces (and tests prove):
  - the summary for THIS exact change must have been shown first (what, why, evidence, risks, how to roll back);
  - both the live code and the candidate must have been measured, with no regression and nothing unmeasurable;
  - a non-destructive known-good tag is left on the code that was running before;
  - after merging, the live tree is measured again; if that is unsafe the change is reverted at once;
  - every step is written to the evolution log. Nothing is pushed anywhere."""
import json
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from backend.system.evaluation import Evaluator


def _brief(r: Optional[dict]) -> str:
    if not r:
        return "not measured yet"
    return (f"{r.get('tests_passed')} tests pass ({r.get('tests_failed')} fail), {r.get('regression_passed')} regression cases pass, "
            f"{r.get('lint_issues')} lint findings, parsing {r.get('intent_us')} µs, import {r.get('import_ms')} ms")


class Deployer:
    def __init__(self, improver, evaluator: Evaluator, backlog, evolution, state_path: Path, clock: Callable[[], float] = time.time):
        self.improver, self.evaluator, self.backlog, self.evolution = improver, evaluator, backlog, evolution
        self.state_path, self.clock = Path(state_path), clock
        self.busy = False

    # ------------------------------------------------------------------ small helpers
    def _staged(self) -> Optional[dict]:
        p = self.improver.pending()
        return p if p and p.get("staged") else None

    def _shown(self) -> str:
        try:
            return json.loads(self.state_path.read_text()).get("shown", "")
        except (OSError, ValueError):
            return ""

    def _mark_shown(self, sha: str) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps({"shown": sha}))

    def _issue_for(self, branch: str) -> str:
        for rec in reversed(self.evolution.all()):
            if rec.get("kind") == "develop" and rec.get("branch") == branch:
                return rec.get("issue", "")
        return ""

    # ------------------------------------------------------------------ what you are asked to approve
    def summary(self) -> str:
        pend = self._staged()
        if not pend:
            return "There is no staged upgrade to summarise. Say 'develop an improvement for' something first."
        sha, branch = pend["sha"], pend["branch"]
        after, before = self.evaluator.latest_for(sha), self.evaluator.latest_for(self.improver._head())
        files = pend.get("files", [])
        areas = sorted({"/".join(f.split("/")[:2]) for f in files})
        lines = [f"Upgrade {sha[:8]} on branch {branch}.",
                 f"Why: {pend.get('request', '')[:300]}",
                 f"What changes: {len(files)} file(s): " + ", ".join(files[:8]) + ("..." if len(files) > 8 else ""),
                 "Parts of me affected: " + (", ".join(areas) or "none"),
                 f"Today's version: {_brief(before)}.",
                 f"This candidate: {_brief(after)}."]
        if before and after:
            lines.append("Evaluation: " + Evaluator.compare(before, after).text())
        else:
            lines.append("Evaluation: incomplete. Say 'test the new implementation' and I will measure it.")
        held = pend.get("held") or []
        risks = ["it touches safety-critical files (" + ", ".join(Path(h).name for h in held[:4]) + ")"] if held else []
        risks.append("microbenchmarks and tests cannot show how it behaves with your real voice, so listen for changes after the restart")
        lines.append("Risks: " + "; ".join(risks) + ".")
        lines.append("Rollback: I leave a known-good tag on today's code and can revert this in one step. Say 'undo your last upgrade'. "
                     "If I cannot start at all, run scripts/daie.py rollback.")
        lines.append("Nothing has been applied. Say 'deploy the upgrade' to apply it, or 'discard the upgrade'.")
        self._mark_shown(sha)
        return "\n".join(lines)

    # ------------------------------------------------------------------ measuring the staged candidate
    def test_candidate(self) -> str:
        pend = self._staged()
        if not pend:
            return "There is no staged upgrade to test."
        sha, branch = pend["sha"], pend["branch"]
        before = self.evaluator.latest_for(self.improver._head()) or self.evaluator.run(self.improver.repo, "baseline")
        after = self.evaluator.run(self.improver.worktree_for(branch), f"cand-{sha[:8]}")
        verdict = Evaluator.compare(before, after)
        self.evolution.add("evaluate", f"candidate {sha[:8]}", sha=sha, branch=branch, result=verdict.kind, message=verdict.text()[:300])
        return f"Before: {_brief(before)}. After: {_brief(after)}. {verdict.text()}"

    # ------------------------------------------------------------------ deploying
    def deploy(self) -> str:
        ok, why = self.improver.enabled()
        if not ok:
            return "Deployment is switched off. " + why
        pend = self._staged()
        if not pend:
            return "There is no staged upgrade to deploy."
        sha, branch = pend["sha"], pend["branch"]
        if self._shown() != sha:
            return self._refuse(sha, "I haven't shown you the summary for this exact upgrade yet. Say 'show the upgrade summary' first.")
        head = self.improver._head()
        before, after = self.evaluator.latest_for(head), self.evaluator.latest_for(sha)
        if not before or not after:
            return self._refuse(sha, "Either today's version or the candidate hasn't been measured. Say 'test the new implementation' first.")
        verdict = Evaluator.compare(before, after)
        if verdict.kind != "no_regression":
            return self._refuse(sha, "I won't deploy it. " + verdict.text())
        tag = "daie-known-good-" + time.strftime("%Y%m%d-%H%M%S", time.localtime(self.clock()))
        self.improver._git("tag", tag, head)                         # non-destructive marker on what is running now
        out = self.improver.approve(allow_staged=True)
        if out.status != "merged":
            return self._refuse(sha, out.message)
        live = self.evaluator.run(self.improver.repo, f"deployed-{out.sha[:8]}")
        health = Evaluator.compare(before, live)
        if health.kind == "unsafe":
            undone = self.improver.undo_last()
            self.evolution.add("rollback", f"automatic rollback of {sha[:8]}", sha=sha, tag=tag, reason=health.text()[:300], result=undone.status)
            return ("I merged it, measured the live code and found a problem, so I rolled it back automatically. " + health.text() +
                    " Today's version is back." if undone.status == "undone" else
                    "I merged it and found a problem but could not roll it back cleanly. Run scripts/daie.py rollback. " + health.text())
        issue = self._issue_for(branch)
        if issue:
            try:
                self.backlog.set_status(issue, "deployed")
            except (KeyError, ValueError):
                pass
        self.evolution.add("deploy", f"deployed {sha[:8]}", sha=sha, merged=out.sha, tag=tag, issue=issue, verdict=health.kind,
                           before=_brief(before), after=_brief(live), improved=health.improved)
        return (f"Deployed. The live code measures: {_brief(live)}. {health.text()} It takes effect when I restart. "
                f"Known-good tag {tag}. Say 'undo your last upgrade' to roll back.")

    def _refuse(self, sha: str, why: str) -> str:
        self.evolution.add("refused", f"did not deploy {sha[:8]}", sha=sha, reason=why[:300])
        return why

    # ------------------------------------------------------------------ the way back
    def rollback(self) -> str:
        out = self.improver.undo_last()
        if out.status == "undone":
            self.evolution.add("rollback", "rolled back the last upgrade", sha=out.sha, reason="you asked", result="undone")
        return out.message

    def discard(self) -> str:
        pend = self.improver.pending()
        out = self.improver.discard()
        if out.status == "discarded":
            self.evolution.add("refused", "discarded a waiting upgrade", sha=(pend or {}).get("sha", ""), reason="you asked")
        return out.message

    # ------------------------------------------------------------------ background wrapper
    def start(self, fn: Callable[[], str], on_done: Callable[[str], None]) -> bool:
        if self.busy:
            return False
        self.busy = True

        def work():
            try:
                msg = fn()
            except Exception as e:
                msg = f"That step crashed: {type(e).__name__}."
            finally:
                self.busy = False
            on_done(msg)
        threading.Thread(target=work, daemon=True, name="deploy").start()
        return True
