"""One-time approval tokens for external writes.

A token covers ONE action, on ONE platform, for ONE exact preview, for five minutes, and works once. Only the user-facing UI may
call issue_approval (a CI test fails if anything else imports it); the improvement engine has no path to create one."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import time
from typing import Optional, Set

TTL_S = 300.0
_KEY = os.urandom(32)                       # per process: tokens do not survive a restart
_USED: Set[str] = set()
_LOCK = threading.Lock()


def _digest(preview: str) -> str:
    return hashlib.sha256(preview.encode("utf-8")).hexdigest()


def issue_approval(platform: str, action: str, preview: str, now: Optional[float] = None) -> str:
    body = {"p": platform.lower(), "a": action.lower(), "h": _digest(preview), "x": (now if now is not None else time.time()) + TTL_S,
            "n": base64.urlsafe_b64encode(os.urandom(9)).decode()}
    raw = base64.urlsafe_b64encode(json.dumps(body, separators=(",", ":")).encode()).decode()
    sig = hmac.new(_KEY, raw.encode(), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_and_consume(token: str, platform: str, action: str, preview: str, now: Optional[float] = None) -> bool:
    try:
        raw, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, hmac.new(_KEY, raw.encode(), hashlib.sha256).hexdigest()):
            return False
        body = json.loads(base64.urlsafe_b64decode(raw.encode()))
    except Exception:                                                # noqa: BLE001
        return False
    if body.get("p") != platform.lower() or body.get("a") != action.lower() or body.get("h") != _digest(preview):
        return False                                                 # a different action, or the preview changed
    if (now if now is not None else time.time()) > float(body.get("x", 0)):
        return False
    with _LOCK:
        if body["n"] in _USED:
            return False
        _USED.add(body["n"])
    return True
