"""Phase 6: turn an approved plan into a staged candidate, measure it, and stop. Nothing is ever applied here.

plan -> baseline measurement -> Claude Code builds it in an isolated git worktree (stage only) ->
candidate measurement -> honest verdict -> evolution record. Deploying is a separate step that needs your yes (Phase 8)."""
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from backend.system.evaluation import Evaluator, Verdict


@dataclass
class DevResult:
    status: str                      # blocked | refused | none | failed | unsafe | regressed | staged
    message: str
    branch: str = ""
    sha: str = ""
    verdict: str = ""


def _brief(summary: dict) -> str:
    return (f"{summary.get('tests_passed')} tests pass, {summary.get('regression_passed')} regression cases pass, "
            f"{summary.get('lint_issues')} lint findings")


class Developer:
    def __init__(self, researcher, improver, evaluator: Evaluator, backlog, evolution, usage, settings,
                 clock: Callable[[], float] = time.time):
        self.researcher, self.improver, self.evaluator = researcher, improver, evaluator
        self.backlog, self.evolution, self.usage, self.settings, self.clock = backlog, evolution, usage, settings, clock
        self.busy = False

    # ------------------------------------------------------------------ entry points
    def start(self, ref: str, on_done: Callable[[str], None], user_initiated: bool = True) -> bool:
        if self.busy:
            return False
        self.busy = True

        def work():
            try:
                msg = self.develop(ref, user_initiated).message
            except Exception as e:                                   # a background job must never die silently
                msg = f"The development run crashed: {type(e).__name__}."
            finally:
                self.busy = False
            on_done(msg)
        threading.Thread(target=work, daemon=True, name="develop").start()
        return True

    def cancel(self) -> None:
        self.improver.cancel()

    def develop(self, ref: str = "", user_initiated: bool = True) -> DevResult:
        ok, why = self.improver.enabled()
        if not ok:
            return DevResult("blocked", "Development is switched off. " + why)
        if not user_initiated and not (self.settings.get("level") >= 3 and self.settings.get("auto_develop")):
            return DevResult("refused", "Unattended development is off. Only you can start it right now.")
        if self.improver.pending():
            return DevResult("refused", "An upgrade is already waiting. Deploy it or discard it before I build another.")
        if not self.usage.allow("develop"):
            return DevResult("refused", "I've used today's development allowance. It resets tomorrow, and only you can raise it, by hand.")

        issue = self.researcher.find_issue(ref) if ref else None
        plan = self.researcher.for_issue(issue.id) if issue else None
        if plan is None:
            plan = self.researcher.plan(ref)
        option = plan.chosen
        issue = issue or self.researcher.find_issue(plan.issue_id)
        request = self._request(plan, option, issue)

        base_sha = self.improver._head()
        baseline = self.evaluator.latest_for(base_sha)
        if not baseline or baseline.get("errors"):
            baseline = self.evaluator.run(self.improver.repo, "baseline")
        if baseline.get("tests_failed") or baseline.get("errors"):
            return DevResult("refused", "The project's own tests don't pass right now, so I won't build on top of it.")

        self.usage.spend("develop")
        out = self.improver.improve(request, stage_only=True)
        if out.status != "staged":
            self._record(plan, option, out.status, out.message)
            return DevResult("failed" if out.status in ("failed", "cancelled", "blocked") else out.status, out.message)

        candidate = self.evaluator.run(self.improver.worktree_for(out.branch), f"cand-{out.sha[:8]}")
        verdict = Evaluator.compare(baseline, candidate)
        self._record(plan, option, "staged-" + verdict.kind, verdict.text(), out.branch, out.sha, baseline, candidate, verdict)
        if verdict.kind == "unsafe":
            self.improver.discard()
            return DevResult("unsafe", "I built a candidate but the evaluation found it unsafe, so I discarded it. " + verdict.text(),
                             out.branch, out.sha, verdict.kind)
        self._advance(issue, verdict, candidate)
        tail = " Nothing has been applied. Say 'show the upgrade summary' to review it." if verdict.kind == "no_regression" \
            else " It is staged but measurably worse in one respect, so I would not deploy it as it is."
        return DevResult(verdict.kind if verdict.kind != "no_regression" else "staged",
                         f"Staged a candidate for {plan.id}. Before: {_brief(baseline)}. After: {_brief(candidate)}. {verdict.text()}{tail}",
                         out.branch, out.sha, verdict.kind)

    # ------------------------------------------------------------------ pieces
    @staticmethod
    def _request(plan, option, issue) -> str:
        parts = [f"Implement this approved plan and nothing else. {('Issue ' + issue.id + ': ' + issue.title + '. ') if issue else ''}",
                 f"Approach: {option.approach}"]
        if option.files:
            parts.append("Files you will probably need: " + ", ".join(option.files) + ".")
        if option.tests:
            parts.append("Add or update these tests: " + "; ".join(option.tests) + ".")
        parts.append("Keep the change small. Do not touch security, policy, audit or regression-case files. Do not delete files.")
        return " ".join(parts)

    def _advance(self, issue, verdict: Verdict, candidate: dict) -> None:
        if not issue or verdict.kind != "no_regression":
            return
        try:
            self.backlog.set_status(issue.id, "sandbox")
            self.backlog.set_status(issue.id, "tested", test_results=_brief(candidate) + ". No regression found.")
        except (KeyError, ValueError):
            pass                                                    # the issue moved on; the candidate is still recorded

    def _record(self, plan, option, result: str, message: str, branch: str = "", sha: str = "",
                before: Optional[dict] = None, after: Optional[dict] = None, verdict: Optional[Verdict] = None) -> None:
        self.evolution.add("develop", option.title, plan=plan.id, issue=plan.issue_id, result=result, message=message[:400],
                           branch=branch, sha=sha, plan_source=plan.source,
                           before=before and _brief(before), after=after and _brief(after),
                           deltas=verdict.deltas if verdict else {}, improved=verdict.improved if verdict else [])
