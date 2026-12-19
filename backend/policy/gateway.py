"""The single Action Gateway: every network call and every external write goes through this module, and nowhere else.

A CI test (tests/test_boundaries.py) fails the build if any other module uses an HTTP client, a socket, a browser launcher or
curl/wget. The gateway hard-blocks billing and payment domains and URLs whose path mentions billing, subscription, checkout,
payment, invoice or plan, for every caller and whatever the policy says. Unknown hosts are blocked."""
from __future__ import annotations

import re
import urllib.error
import urllib.request
from typing import Callable, Optional
from urllib.parse import urlparse

from .approvals import verify_and_consume
from .policy import BLOCKED_PATH_WORDS, Policy

READ_ACTIONS = ("read", "list", "get", "search", "fetch", "view")
PLATFORMS = ("gmail", "github", "social")


class Blocked(Exception):
    def __init__(self, rule: str, reason: str):
        super().__init__(reason)
        self.rule, self.reason = rule, reason


_policy: Policy = Policy()
_audit = None                      # set by configure(); None means "do not log" (so tests never write to the real audit log)


def configure(policy: Optional[Policy] = None, audit=None) -> None:
    global _policy, _audit
    if policy is not None:
        _policy = policy
    if audit is not None:
        _audit = audit


def _deny(rule: str, reason: str, **fields) -> None:
    if _audit is not None:
        try:
            _audit.write("blocked", rule=rule, reason=reason, **fields)
        except Exception:                                            # noqa: BLE001
            pass
    raise Blocked(rule, reason)


def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def _path_words(url: str) -> list:
    return [w for w in re.split(r"[^a-z0-9]+", urlparse(url).path.lower()) if w]


def _billing_reason(url: str, policy: Policy) -> Optional[str]:
    host = _host(url)
    for dom in policy.blocked_domains:
        if host == dom or host.endswith("." + dom):
            return f"{host} is a payment or billing site"
    for w in _path_words(url):
        base = w[:-1] if w.endswith("s") else w
        if base in BLOCKED_PATH_WORDS:
            return f"the address mentions '{w}', which is on the billing deny-list"
    return None


def check(url: str, policy: Optional[Policy] = None) -> None:
    """Raise Blocked unless this address may be called by the program."""
    pol = policy or _policy
    u = urlparse(url)
    if u.scheme not in ("http", "https"):
        _deny("scheme", f"only http and https addresses are allowed, not {u.scheme or 'none'}", url=url[:120])
    why = _billing_reason(url, pol)
    if why:
        _deny("billing", why, url=url[:120])
    host = _host(url)
    if host not in pol.allowed_hosts:
        _deny("unknown_host", f"{host or 'that address'} is not on the allowed list", url=url[:120])


def check_browse(url: str, policy: Optional[Policy] = None) -> None:
    """For links the user asks to open in their own browser: the billing and payment block applies; other sites are the user's call."""
    pol = policy or _policy
    if urlparse(url).scheme not in ("http", "https"):
        _deny("scheme", "I only open web addresses", url=url[:120])
    why = _billing_reason(url, pol)
    if why:
        _deny("billing", why, url=url[:120])


def open_in_browser(url: str, opener: Optional[Callable[[str], object]] = None) -> None:
    check_browse(url)
    if opener is None:
        import webbrowser
        opener = webbrowser.open
    opener(url)


def make_request(url: str, method: str = "GET", data: Optional[bytes] = None, headers: Optional[dict] = None):
    return urllib.request.Request(url, method=method, data=data, headers=headers or {})


# --- HTTP (the one place an HTTP client is imported) -------------------------------------------
def open_request(req: "urllib.request.Request", timeout: float):
    check(req.full_url)
    return urllib.request.urlopen(req, timeout=timeout)            # noqa: S310  (scheme is checked above)


def get(url: str, timeout: float = 5.0):
    import httpx
    check(url)
    return httpx.get(url, timeout=timeout)


def post(url: str, json=None, timeout: float = 5.0):
    import httpx
    check(url)
    return httpx.post(url, json=json, timeout=timeout)


def stream(method: str, url: str, json=None, timeout: float = 60.0, connect: float = 2.0):
    """Context manager for a streamed response (httpx's own)."""
    import httpx
    check(url)
    return httpx.stream(method, url, json=json, timeout=httpx.Timeout(timeout, connect=connect))


# --- external writes (Gmail, GitHub, social) -----------------------------------------------------
def external_write(platform: str, action: str, preview: str, token: Optional[str],
                   executor: Optional[Callable[[str, str, str], object]] = None):
    """Any action beyond reading on Gmail, GitHub or social media needs a one-time approval token for exactly this preview.
    The tokens are issued only by the user-facing UI, never by anything in the assistant or the improvement engine."""
    p, a = platform.lower(), action.lower()
    if p not in PLATFORMS:
        _deny("unknown_platform", f"{platform} is not a platform I may act on", action=a)
    if a in READ_ACTIONS:
        if executor is None:
            _deny("no_integration", f"{p} is not connected", action=a)
        return executor(p, a, preview)
    if not token or not verify_and_consume(token, p, a, preview):
        _deny("no_approval", f"{a} on {p} needs your approval for this exact action, and none was given", platform=p, action=a)
    if executor is None:
        _deny("no_integration", f"{p} is not connected", action=a)
    return executor(p, a, preview)
