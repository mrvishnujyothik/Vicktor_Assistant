"""Startup (and hourly) credential audit: finds anything that would let the program touch money or write to Gmail, GitHub or social
media, and refuses the integration (or, for payment data, the self-improvement engine). It reports WHAT and WHERE, never the value.
It only reads. The Gmail and GitHub probes are injected so they can be tested without a network; the default probes go through the
gateway-checked policy, so with no token configured nothing is called at all."""
from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .policy import ALLOWED_GMAIL_SCOPES, BLOCKED_DOMAINS, FORBIDDEN_GMAIL_SCOPES


@dataclass
class Finding:
    kind: str
    where: str
    line: int = 0

    def __str__(self) -> str:
        return f"{self.kind} in {self.where}" + (f" line {self.line}" if self.line else "")


@dataclass
class AuditReport:
    payment: List[Finding] = field(default_factory=list)
    integrations: Dict[str, Tuple[bool, str]] = field(default_factory=dict)       # name -> (may load, why not)
    scrubbed_cookies: int = 0

    @property
    def daie_ok(self) -> bool:
        return not self.payment

    def problems(self) -> List[str]:
        out = [f"payment data: {f}" for f in self.payment]
        out += [f"{n}: {why}" for n, (ok, why) in self.integrations.items() if not ok]
        return out


_CARD = re.compile(r"(?<![\w.])(?:\d[ -]?){12,18}\d(?![\w.])")
_UPI = re.compile(r"(?<![\w.])[\w.\-]{2,}@(?:ok(?:axis|sbi|hdfcbank|icici)|ybl|ibl|axl|paytm|upi|apl|sbi|hdfcbank|icici|axisbank|fbl|pthdfc)\b", re.I)
_IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_KEYS = re.compile(r"\b(?:sk_live_|rk_live_|pk_live_|rzp_live_|rzp_key_live)[A-Za-z0-9_]{6,}")
_BANK_CTX = re.compile(r"(?i)\b(?:account|a/c|acct)\s*(?:no|number|num|#)?\b[^\n]{0,20}?\b\d{9,18}\b")
_SOCIAL = re.compile(r"(?i)^(?:twitter|x|instagram|facebook|meta|linkedin|tiktok|mastodon|bluesky|threads|youtube|reddit|pinterest)_[A-Z0-9_]*"
                     r"(?:token|secret|key|password|cookie)")
GMAIL_ENV = ("GMAIL_ACCESS_TOKEN", "GMAIL_OAUTH_TOKEN", "GOOGLE_ACCESS_TOKEN")
GITHUB_ENV = ("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT")
CLASSIC_GITHUB = re.compile(r"^(?:ghp|gho|ghu|ghs|ghr)_")


def luhn_ok(digits: str) -> bool:
    ds = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(ds) <= 19:
        return False
    total, alt = 0, False
    for d in reversed(ds):
        if alt:
            d *= 2
            d -= 9 if d > 9 else 0
        total, alt = total + d, not alt
    return total % 10 == 0


def scan_text(text: str, where: str) -> List[Finding]:
    found: List[Finding] = []
    for n, line in enumerate(text.splitlines(), 1):
        for m in _CARD.finditer(line):
            if luhn_ok(m.group(0)):
                found.append(Finding("card number", where, n))
        if _UPI.search(line):
            found.append(Finding("UPI id", where, n))
        if _IFSC.search(line) and _BANK_CTX.search(line):
            found.append(Finding("bank account details", where, n))
        elif _BANK_CTX.search(line) and re.search(r"(?i)ifsc|bank", line):
            found.append(Finding("bank account details", where, n))
        if _KEYS.search(line):
            found.append(Finding("live payment API key", where, n))
    return found


def scan_payment(root: Path, env: Mapping[str, str], extra_files: Sequence[Path] = ()) -> List[Finding]:
    cfg = sorted((root / "config").glob("*")) if (root / "config").is_dir() else []
    files: List[Path] = [root / ".env", *cfg, *extra_files]
    found: List[Finding] = []
    for f in files:
        try:
            if f.is_file() and f.stat().st_size < 1_000_000:
                found += scan_text(f.read_text(errors="ignore"), str(f.relative_to(root)) if root in f.parents else f.name)
        except OSError:
            continue
    for k, v in env.items():                                           # the process environment is readable too (values never printed)
        if any(x.search(v or "") for x in (_KEYS, _UPI)) or any(luhn_ok(m.group(0)) for m in _CARD.finditer(v or "")):
            found.append(Finding("payment data", f"environment variable {k}"))
    return found


# --- Gmail --------------------------------------------------------------------------------
def audit_gmail(env: Mapping[str, str], fetch_scopes: Optional[Callable[[str], Sequence[str]]] = None) -> Tuple[bool, str]:
    token = next((env[k] for k in GMAIL_ENV if env.get(k)), "")
    if not token:
        return True, ""                                                # nothing configured: nothing to load
    if fetch_scopes is None:
        return False, "a Gmail token is present but its scopes cannot be verified here, so I refuse it"
    try:
        scopes = list(fetch_scopes(token))
    except Exception as e:                                             # noqa: BLE001  (fail closed)
        return False, f"its scopes could not be checked ({type(e).__name__}), so I refuse it"
    bad = [s for s in scopes if s not in ALLOWED_GMAIL_SCOPES or any(f in s for f in FORBIDDEN_GMAIL_SCOPES)]
    if bad:
        return False, "the token grants more than read-only access (" + ", ".join(b.rsplit("/", 1)[-1] for b in bad[:3]) + ")"
    return True, ""


# --- GitHub --------------------------------------------------------------------------------
def audit_github(env: Mapping[str, str], allowed_repo: str = "",
                 probe: Optional[Callable[[str], Dict]] = None) -> Tuple[bool, str]:
    token = next((env[k] for k in GITHUB_ENV if env.get(k)), "")
    if not token:
        return True, ""
    if CLASSIC_GITHUB.match(token):
        return False, "that is a classic GitHub token, which is too broad. Only a fine-grained token limited to one repository is accepted"
    if not token.startswith("github_pat_"):
        return False, "that does not look like a fine-grained GitHub token, so I refuse it"
    if not allowed_repo:
        return False, "no allowed repository is set in the policy, so I cannot confirm the token is limited to one"
    if probe is None:
        return False, "the token's reach cannot be verified here, so I refuse it"
    try:
        info = probe(token)
    except Exception as e:                                             # noqa: BLE001
        return False, f"its reach could not be checked ({type(e).__name__}), so I refuse it"
    repos = {r.lower() for r in info.get("repos", [])}
    if repos != {allowed_repo.lower()}:
        return False, "the token can reach repositories other than the allowed one"
    if info.get("orgs") or set(info.get("permissions", [])) - {"contents"}:
        return False, "the token has organisation or non-contents permissions"
    return True, ""


# --- social --------------------------------------------------------------------------------
def audit_social(env: Mapping[str, str]) -> Tuple[bool, str]:
    names = sorted(k for k in env if _SOCIAL.match(k) and env.get(k))
    if names:
        return False, "a social-media credential is present (" + names[0] + "), and I do not load any that could post"
    return True, ""


# --- browser profile -------------------------------------------------------------------------
def scrub_browser_profile(profile: Path) -> int:
    """Delete cookies for billing and payment domains from the assistant's own browser profile. Returns how many were removed."""
    removed = 0
    for db in list(Path(profile).glob("**/Cookies")) + list(Path(profile).glob("**/cookies.sqlite")):
        try:
            con = sqlite3.connect(str(db))
            cols = {r[1] for r in con.execute("pragma table_info(cookies)")} or {r[1] for r in con.execute("pragma table_info(moz_cookies)")}
            table = "cookies" if "host_key" in cols else "moz_cookies"
            col = "host_key" if "host_key" in cols else "host"
            for dom in BLOCKED_DOMAINS:
                cur = con.execute(f"delete from {table} where {col} = ? or {col} like ?", (dom, "%." + dom))
                removed += cur.rowcount or 0
            con.commit()
            con.close()
        except sqlite3.Error:
            continue
    return removed


def run_audit(root: Path, env: Optional[Mapping[str, str]] = None, allowed_repo: str = "", profile: Optional[Path] = None,
              gmail_probe: Optional[Callable] = None, github_probe: Optional[Callable] = None) -> AuditReport:
    env = dict(os.environ if env is None else env)
    rep = AuditReport(payment=scan_payment(Path(root), env))
    rep.integrations["gmail"] = audit_gmail(env, gmail_probe)
    rep.integrations["github"] = audit_github(env, allowed_repo, github_probe)
    rep.integrations["social"] = audit_social(env)
    if profile is not None and Path(profile).exists():
        rep.scrubbed_cookies = scrub_browser_profile(Path(profile))
    return rep
