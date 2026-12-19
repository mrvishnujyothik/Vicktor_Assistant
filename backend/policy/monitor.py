"""Runs the policy check and the credential audit at boot and every hour, and tells the rest of the program what is allowed.
It fails closed: if anything is wrong the affected part is switched off, an alert is printed and written to the audit log."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Mapping, Optional

from . import gateway
from .credential_audit import AuditReport, run_audit
from .policy import PolicyState, load_policy


class BoundaryMonitor:
    def __init__(self, root: Path, policy_dir: Optional[Path] = None, env: Optional[Mapping[str, str]] = None, audit=None,
                 notify: Callable[[str], None] = print, interval_s: float = 3600.0, profile: Optional[Path] = None,
                 gmail_probe=None, github_probe=None):
        self.root, self.policy_dir, self.env, self.audit = Path(root), policy_dir, env, audit
        self.notify, self.interval_s, self.profile = notify, interval_s, profile
        self.gmail_probe, self.github_probe = gmail_probe, github_probe
        self.state: PolicyState = PolicyState("missing", reason="not checked yet")
        self.report: AuditReport = AuditReport()
        self._last: tuple = ()
        self._stop = threading.Event()

    def check(self) -> bool:
        self.state = load_policy(self.policy_dir)
        self.report = run_audit(self.root, self.env, self.state.policy.github_allowed_repo, self.profile, self.gmail_probe, self.github_probe)
        gateway.configure(policy=self.state.policy, audit=self.audit)       # even in safe mode the floor still applies
        issues = ([] if self.state.ok else [self.state.reason]) + self.report.problems()
        key = tuple(issues)
        if key != self._last:                                               # alert on change, not every hour
            self._last = key
            for i in issues:
                self.notify(f"[boundary] {i}")
            if self.audit is not None:
                self.audit.write("boundary_check", daie=self.daie_enabled, policy=self.state.status, issues=issues,
                                 scrubbed_cookies=self.report.scrubbed_cookies)
        return self.daie_enabled

    @property
    def daie_enabled(self) -> bool:
        return self.state.ok and self.report.daie_ok

    @property
    def reason(self) -> str:
        if not self.state.ok:
            return self.state.reason
        if not self.report.daie_ok:
            return "I found payment details where I can read them (" + str(self.report.payment[0]) + "), so self-improvement is off until they are removed."
        return ""

    def integration_allowed(self, name: str) -> bool:
        return self.report.integrations.get(name, (False, ""))[0]

    def start(self) -> None:
        self.check()
        threading.Thread(target=self._loop, daemon=True, name="boundary-monitor").start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.check()
            except Exception as e:                                          # noqa: BLE001  (a failed check turns things off)
                self.state = PolicyState("invalid", reason=f"The boundary check itself failed ({type(e).__name__}).")

    def stop(self) -> None:
        self._stop.set()
