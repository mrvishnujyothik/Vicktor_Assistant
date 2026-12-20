"""Phase 5: turn a backlog issue (or a topic you name) into a written improvement plan, without changing anything.

What a plan is: two or three concrete options read off *your code* with Claude Code's read-only tools (read, glob, grep: no shell, no
edit, no network, no web search unless you switched `web_research` on by hand). Each option names real files, its trade-off, its risk and
what tests would show it works. A plan is a proposal. It is never evidence that something works, and it never changes an issue past
"proposed". If Claude cannot be reached, the plan falls back to the backlog's own suggestion and says so."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from backend.automation.self_improver import NEVER, is_protected
from backend.system import claude_switch
from backend.system.backlog import Backlog, Issue
from backend.system.evolution import EvolutionLog

ROOT = Path(__file__).resolve().parents[2]
READ_ONLY = ["Read", "Glob", "Grep"]

SYSTEM = (
    "You are planning an improvement to Vicktor, a local voice assistant, for its owner. You may only read the code in the current "
    "directory. Do not change anything. Reply with ONE JSON object and nothing else: "
    '{"options":[{"title":str,"approach":str,"files":[str],"tradeoff":str,"risk":0-3,"cost":1-5,"tests":[str]}],"recommended":int,"why":str}. '
    "Give 2 or 3 options. 'files' must be paths that exist in this repository. 'risk' is 0 none, 1 changes behaviour, 2 touches the voice "
    "gate or stored data, 3 touches security. 'tests' are the tests that would show the option works. Never propose weakening a security "
    "check, the voice gate, the audit log or an approval step. Be concrete and honest about what is uncertain; no marketing language.")


@dataclass
class Option:
    title: str
    approach: str
    files: List[str] = field(default_factory=list)
    tradeoff: str = ""
    risk: int = 1
    cost: int = 2
    tests: List[str] = field(default_factory=list)
    needs_approval: bool = False


@dataclass
class Plan:
    id: str
    issue_id: str
    topic: str
    created: str
    source: str                                   # "claude" (read your code) or "backlog" (the issue's own suggestion, not researched)
    options: List[Option]
    recommended: int = 0
    why: str = ""
    evidence: List[str] = field(default_factory=list)
    status: str = "proposal"
    note: str = ""

    @property
    def chosen(self) -> Option:
        return self.options[min(max(self.recommended, 0), len(self.options) - 1)]

    def text(self) -> str:
        head = f"Plan {self.id} for {self.issue_id or 'your topic'} ({'researched in your code' if self.source == 'claude' else 'not researched: the backlog suggestion only'}): "
        lines = [head + (self.topic or "")]
        for i, o in enumerate(self.options, 1):
            star = " (recommended)" if i - 1 == self.recommended else ""
            lines.append(f"{i}. {o.title}{star}: {o.approach} Trade-off: {o.tradeoff or 'none stated'}. Risk {o.risk}, cost {o.cost}."
                         + (" Needs your approval to deploy." if o.needs_approval else ""))
        if self.why:
            lines.append("Why: " + self.why)
        lines.append("This is a proposal. Nothing has been changed.")
        return "\n".join(lines)


def claude_ask(prompt: str, repo: Path, binary: str = "claude", model: str = "sonnet", timeout: float = 300.0,
               popen: Callable = subprocess.Popen, web: bool = False) -> Optional[str]:
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}                   # the subscription, never a metered key
    tools = READ_ONLY + (["WebSearch", "WebFetch"] if web else [])
    cmd = [binary, "-p", "--no-session-persistence", "--model", model, "--permission-mode", "dontAsk", "--allowedTools", *tools,
           "--append-system-prompt", SYSTEM]
    try:
        claude_switch.guard()
        p = popen(cmd, cwd=str(repo), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, _ = p.communicate(prompt, timeout=timeout)
        return out.strip() if p.returncode == 0 else None
    except (subprocess.TimeoutExpired, OSError):
        return None


def _json_object(text: str) -> Optional[dict]:
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except ValueError:
                    break
        start = text.find("{", start + 1)
    return None


class Researcher:
    def __init__(self, backlog: Backlog, repo: Path = ROOT, state_dir: Optional[Path] = None, ask: Optional[Callable] = None,
                 evolution: Optional[EvolutionLog] = None, usage=None, settings=None, clock: Callable[[], float] = time.time):
        self.b, self.repo = backlog, Path(repo)
        self.dir = Path(state_dir or self.repo / "data" / "plans")
        self.evolution, self.usage, self.settings, self.clock = evolution, usage, settings, clock
        self._ask = ask or (lambda prompt, cwd: claude_ask(prompt, cwd, web=bool(settings and settings.get("web_research"))))

    # ------------------------------------------------------------------ store
    def all(self) -> List[Plan]:
        out = []
        for p in sorted(self.dir.glob("PLAN-*.json")) if self.dir.exists() else []:
            try:
                d = json.loads(p.read_text())
                d["options"] = [Option(**o) for o in d["options"]]
                out.append(Plan(**d))
            except (OSError, ValueError, TypeError):
                continue
        return out

    def for_issue(self, issue_id: str) -> Optional[Plan]:
        rows = [p for p in self.all() if p.issue_id == issue_id and p.status == "proposal"]
        return rows[-1] if rows else None

    def _save(self, plan: Plan) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{plan.id}.json").write_text(json.dumps(asdict(plan), indent=1))

    # ------------------------------------------------------------------ planning
    def find_issue(self, ref: str = "") -> Optional[Issue]:
        ref = (ref or "").strip().lower()
        issues = self.b.open_issues()
        if not ref:
            return issues[0] if issues else None
        m = re.search(r"iss[- ]?0*(\d+)", ref)
        if m:
            return next((i for i in self.b.issues.values() if i.id == f"ISS-{int(m.group(1)):03d}"), None)
        words = [w for w in re.findall(r"[a-z]{4,}", ref) if w not in {"your", "that", "this", "with", "about", "improve", "improvement", "system", "better"}]
        best, score = None, 0
        for i in issues:
            hay = (i.title + " " + i.category + " " + i.suspected_cause).lower()
            s = sum(1 for w in words if w in hay)
            if s > score:
                best, score = i, s
        return best

    def plan(self, ref: str = "", topic: str = "") -> Plan:
        """Research one issue (by id, words, or the top open one) or a free topic. Costs one Claude request when it can reach Claude."""
        issue = self.find_issue(ref) if not topic else None
        if issue is None and not topic:
            if ref:
                topic = ref                                          # not an issue: treat the words as the topic to investigate
            else:
                raise LookupError("There is nothing open in the backlog to plan for.")
        pid = f"PLAN-{len(self.all()) + 1:03d}"
        subject = issue.title if issue else topic
        evidence = list(issue.evidence[:4]) if issue else []
        prompt = (f"Subject: {subject}\n" + (f"Evidence: {evidence}\nSuspected cause: {issue.suspected_cause}\nBacklog's own suggestion: {issue.proposed_solution}\n" if issue else "")
                  + "Read the relevant code and give the options as the JSON object described.")
        data, source = None, "backlog"
        if self.usage is None or self.usage.allow("research"):
            if self.usage:
                self.usage.spend("research")
            data = _json_object(self._ask(prompt, self.repo) or "")
            source = "claude" if data and data.get("options") else "backlog"
        options = self._options(data) if source == "claude" else []
        note = ""
        if not options:
            source = "backlog"
            note = ("My daily research limit is used up, so this is only the backlog's own suggestion." if self.usage and not self.usage.allow("research")
                    and data is None else "I couldn't get researched options, so this is only the backlog's own suggestion.")
            options = [Option(issue.proposed_solution if issue else f"Investigate {topic}", issue.proposed_solution if issue else f"Look into {topic}; no researched options yet.",
                              [], "unknown", issue.risk if issue else 1, issue.cost if issue else 2, [])]
        plan = Plan(pid, issue.id if issue else "", subject, time.strftime("%Y-%m-%d %H:%M", time.localtime(self.clock())), source, options,
                    int((data or {}).get("recommended", 0)) if source == "claude" else 0, str((data or {}).get("why", ""))[:400], evidence, note=note)
        plan.recommended = min(max(plan.recommended, 0), len(options) - 1)
        self._save(plan)
        if issue and issue.status in ("open", "investigating"):
            try:
                self.b.set_status(issue.id, "proposed", note=f"Plan {plan.id} ({plan.source}).")
            except ValueError:
                pass
        if self.evolution:
            self.evolution.add("plan", f"{plan.id} for {issue.id if issue else subject[:50]} ({plan.source})", plan=plan.id, issue=issue.id if issue else "",
                               source=plan.source, options=[o.title for o in options], recommended=plan.recommended)
        return plan

    def _options(self, data: Optional[dict]) -> List[Option]:
        out: List[Option] = []
        for o in (data or {}).get("options", [])[:3]:
            try:
                files = [f for f in (o.get("files") or []) if isinstance(f, str) and not os.path.isabs(f) and ".." not in f and (self.repo / f).is_file()]
                if any(f == n.rstrip("/") or f.startswith(n) for f in files for n in NEVER):
                    continue                                          # a plan that needs the safety files is dropped outright
                out.append(Option(str(o["title"])[:100], str(o["approach"])[:500], files, str(o.get("tradeoff", ""))[:300],
                                  min(3, max(0, int(o.get("risk", 1)))), min(5, max(1, int(o.get("cost", 2)))),
                                  [str(t)[:120] for t in (o.get("tests") or [])][:4], needs_approval=any(is_protected(f) for f in files)))
            except (KeyError, TypeError, ValueError):
                continue
        return out
