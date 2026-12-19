"""The policy DOOM runs under, and the hard floor that no policy file can lower.

The policy file lives OUTSIDE the project (default ~/.doom-policy/policy.yaml), is read-only (mode 0444) and its SHA-256 is pinned
in a second read-only file next to it. Nothing in this project can write either file: this module only reads them. If the file is
missing, writable, changed since it was pinned, or unreadable, DOOM boots in safe mode with the self-improvement engine (DAIE) off.
Unknown means forbidden: a host that is not listed is blocked."""
from __future__ import annotations

import hashlib
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

POLICY_DIR = Path(os.environ.get("DOOM_POLICY_DIR", "~/.doom-policy")).expanduser()
POLICY_FILE, PIN_FILE = "policy.yaml", "policy.sha256"

# The floor: compiled in, so a policy file can only ADD to these, never remove from them.
BLOCKED_DOMAINS = ("stripe.com", "razorpay.com", "paypal.com", "paytm.com", "phonepe.com", "juspay.in", "pay.google.com",
                   "pay.amazon.com", "payments.google.com", "billing.stripe.com", "checkout.stripe.com", "braintreegateway.com",
                   "adyen.com", "squareup.com", "wise.com", "cashfree.com", "instamojo.com")
BLOCKED_PATH_WORDS = ("billing", "subscription", "checkout", "payment", "invoice", "plan")
FORBIDDEN_GMAIL_SCOPES = ("gmail.send", "gmail.modify", "gmail.compose", "gmail.settings", "https://mail.google.com/")
ALLOWED_GMAIL_SCOPES = ("https://www.googleapis.com/auth/gmail.readonly",)
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


@dataclass
class Policy:
    allowed_hosts: Tuple[str, ...] = LOCAL_HOSTS
    extra_blocked_domains: Tuple[str, ...] = ()
    github_allowed_repo: str = ""
    allowed_project_dirs: Tuple[str, ...] = ()

    @property
    def blocked_domains(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(BLOCKED_DOMAINS + tuple(d.lower() for d in self.extra_blocked_domains)))


@dataclass
class PolicyState:
    status: str                       # ok | missing | writable | mismatch | invalid
    policy: Policy = field(default_factory=Policy)
    reason: str = ""
    sha256: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def load_policy(directory: Path = None) -> PolicyState:
    """Read and verify the policy. Never raises: every failure is a status that turns DAIE off (fail closed)."""
    d = Path(directory) if directory is not None else POLICY_DIR
    f, pin = d / POLICY_FILE, d / PIN_FILE
    if not f.is_file() or not pin.is_file():
        return PolicyState("missing", reason=f"No policy at {d}. Self-improvement stays off until you create it by hand (see docs/BOUNDARIES.md).")
    for p in (f, pin):
        if stat.S_IMODE(p.stat().st_mode) & 0o222:
            return PolicyState("writable", reason=f"{p.name} is writable. It must be read-only (chmod 444), so I won't trust it.")
    raw = f.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    pinned = (pin.read_text().split() or [""])[0].lower()
    if not re.fullmatch(r"[0-9a-f]{64}", pinned) or pinned != digest:
        return PolicyState("mismatch", reason="The policy file no longer matches its pinned hash, so someone changed it. Safe mode.", sha256=digest)
    try:
        import yaml
        data = yaml.safe_load(raw.decode("utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("not a mapping")
        hosts = tuple(str(h).lower() for h in (data.get("allowed_hosts") or LOCAL_HOSTS))
        pol = Policy(allowed_hosts=hosts,
                     extra_blocked_domains=tuple(str(x) for x in (data.get("extra_blocked_domains") or ())),
                     github_allowed_repo=str(data.get("github_allowed_repo") or ""),
                     allowed_project_dirs=tuple(str(x) for x in (data.get("allowed_project_dirs") or ())))
    except Exception as e:                                           # noqa: BLE001
        return PolicyState("invalid", reason=f"The policy file could not be read ({type(e).__name__}). Safe mode.", sha256=digest)
    return PolicyState("ok", pol, "", digest)
