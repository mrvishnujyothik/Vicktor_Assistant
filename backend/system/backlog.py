"""The improvement backlog: every weakness found from evidence, once, with what was seen and what is still unknown.

An issue is identified by a fingerprint, so the same problem seen again adds to the evidence instead of creating a duplicate.
Statuses are honest and ordered: open -> investigating -> proposed -> sandbox -> tested -> deployed (or closed / blocked_by_policy).
Nothing in this module can move an issue to sandbox, tested or deployed by itself: only the later phases (and you) do that."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

CATEGORIES = ("intelligence", "memory", "voice", "execution", "performance")
SEVERITY = {"low": 1, "medium": 2, "high": 3, "critical": 4}
STATUSES = ("open", "investigating", "proposed", "sandbox", "tested", "deployed", "closed", "blocked_by_policy")
ALLOWED = {"open": {"investigating", "proposed", "closed", "blocked_by_policy"}, "investigating": {"open", "proposed", "closed", "blocked_by_policy"},
           "proposed": {"investigating", "sandbox", "closed", "blocked_by_policy"}, "sandbox": {"tested", "proposed", "closed"},
           "tested": {"deployed", "sandbox", "closed"}, "deployed": {"open", "closed"}, "closed": {"open"}, "blocked_by_policy": {"closed"}}


@dataclass
class Issue:
    fingerprint: str
    category: str
    title: str
    severity: str
    evidence: List[str]
    suspected_cause: str
    proposed_solution: str
    expected_benefit: str
    cost: int = 2                                   # 1 small config change .. 5 large engineering; a fixed estimate per rule, not a guess per run
    id: str = ""
    status: str = "open"
    occurrences: int = 1
    first_seen: str = ""
    last_seen: str = ""
    test_results: str = "not tested"
    note: str = ""

    def priority(self) -> float:
        """User impact x how often it happens, divided by what it costs to fix."""
        return round(SEVERITY[self.severity] * (1 + math.log1p(self.occurrences)) / max(1, self.cost), 2)


class Backlog:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        self.path, self.clock = Path(path), clock
        self.issues: Dict[str, Issue] = {}
        self._load()

    def _stamp(self) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(self.clock()))

    def _load(self) -> None:
        try:
            for d in json.loads(self.path.read_text()):
                self.issues[d["fingerprint"]] = Issue(**d)
        except (OSError, ValueError, TypeError, KeyError):
            self.issues = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(i) for i in self.issues.values()], indent=1, ensure_ascii=False))
        os.replace(tmp, self.path)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def upsert(self, found: Issue) -> Issue:
        """Add a new issue, or add this sighting to the existing one (its status and notes are never overwritten)."""
        assert found.category in CATEGORIES and found.severity in SEVERITY
        cur = self.issues.get(found.fingerprint)
        if cur is None:
            found.id = f"ISS-{len(self.issues) + 1:03d}"
            found.first_seen = found.last_seen = self._stamp()
            self.issues[found.fingerprint] = found
            self._save()
            return found
        cur.occurrences += max(1, found.occurrences)
        cur.last_seen = self._stamp()
        cur.evidence = found.evidence[:6]                                    # the freshest evidence replaces the old
        cur.title, cur.suspected_cause, cur.proposed_solution, cur.expected_benefit = found.title, found.suspected_cause, found.proposed_solution, found.expected_benefit
        if SEVERITY[found.severity] > SEVERITY[cur.severity]:
            cur.severity = found.severity
        if cur.status in ("closed", "deployed"):                             # it came back: reopen it and say so
            cur.status, cur.note = "open", f"Seen again on {cur.last_seen} after being {cur.status}."
        self._save()
        return cur

    def set_status(self, issue_id: str, status: str, test_results: Optional[str] = None, note: str = "") -> Issue:
        issue = next((i for i in self.issues.values() if i.id == issue_id), None)
        if issue is None:
            raise KeyError(issue_id)
        if status not in STATUSES or (status != issue.status and status not in ALLOWED[issue.status]):
            raise ValueError(f"{issue.status} -> {status} is not allowed")
        issue.status = status
        if test_results is not None:
            issue.test_results = test_results
        if note:
            issue.note = note
        self._save()
        return issue

    def open_issues(self) -> List[Issue]:
        return sorted((i for i in self.issues.values() if i.status not in ("closed", "deployed")), key=lambda i: -i.priority())

    def text(self, limit: int = 5) -> str:
        top = self.open_issues()
        if not top:
            return "Nothing is open in my improvement backlog."
        first = f"{len(top)} open issue{'s' if len(top) != 1 else ''}. The most important: {top[0].title}."
        rows = "\n".join(f"- {i.id} [{i.severity}, seen {i.occurrences}x, {i.status}] {i.title}" for i in top[:limit])
        return first + "\n" + rows
