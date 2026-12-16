"""When Claude cannot answer (usage limit reached, rate limited, overloaded), keep working instead of going silent.

Order of fallbacks, all of them announced out loud and shown on the dashboard, none of them pretending to be Claude:
  1. Doom's big model is limited -> Claude's lighter model (still Claude).
  2. Claude is limited -> a small local model on this Mac (Ollama), until Claude's reset time (or 15 minutes when unknown).
  3. Nothing available -> an honest message; voice commands for the Mac keep working because they never needed Claude.
Nothing here buys credits or touches billing."""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Iterator, List, Optional

LIMIT_RX = re.compile(r"usage limit|rate[ _-]?limit|limit reached|hit your limit|reached your limit|out of (?:credits|usage|tokens|messages)|quota|"
                      r"credit balance|too many requests|overloaded|capacity|\b429\b|\b529\b|resets? (?:at|in)|try again (?:later|after|in)", re.I)
DEFAULT_PAUSE = 900.0          # seconds to leave Claude alone when the message gives no reset time
MAX_PAUSE = 6 * 3600.0


class ClaudeError(RuntimeError):
    """Claude answered with an error. `limit` = a usage/rate limit (worth switching brains), `retry_after` seconds if it said when."""
    def __init__(self, message: str, limit: bool = False, retry_after: Optional[float] = None):
        super().__init__(message)
        self.limit, self.retry_after = limit, retry_after


def retry_after_from(text: str, now: Optional[float] = None) -> Optional[float]:
    """'...limit reached|1767225600' (epoch) or 'resets in 2 hours' / 'resets at 5pm' -> seconds from now, else None."""
    now = time.time() if now is None else now
    m = re.search(r"\|\s*(\d{10})\b", text)
    if m:
        return min(MAX_PAUSE, max(60.0, float(m.group(1)) - now))
    m = re.search(r"in\s+(\d+(?:\.\d+)?)\s*(second|minute|hour|min|hr|h|m|s)\w*", text, re.I)
    if m:
        n, u = float(m.group(1)), m.group(2).lower()
        return min(MAX_PAUSE, max(60.0, n * (3600 if u in ("hour", "hr", "h") else 60 if u in ("minute", "min", "m") else 1)))
    m = re.search(r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text, re.I)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower()
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        lt = time.localtime(now)
        target = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h % 24, mi, 0, 0, 0, -1))
        if target <= now:
            target += 86400
        return min(MAX_PAUSE, max(60.0, target - now))
    return None


def error_from(text: str, is_limit: Optional[bool] = None) -> ClaudeError:
    text = (text or "claude error").strip()
    lim = bool(LIMIT_RX.search(text)) if is_limit is None else is_limit
    return ClaudeError(text[:200], limit=lim, retry_after=retry_after_from(text) if lim else None)


def is_limit(exc: BaseException) -> bool:
    return bool(getattr(exc, "limit", False)) or bool(LIMIT_RX.search(str(exc)))


class OllamaClient:
    """A small local model through Ollama's HTTP API (localhost only). Same `stream(model, system, messages)` shape as the Claude clients."""
    def __init__(self, model: str = "qwen3.5:2b", host: str = "http://127.0.0.1:11434", max_tokens: int = 220, timeout: float = 60.0):
        self.model, self.host, self.max_tokens, self.timeout = model, host.rstrip("/"), max_tokens, timeout
        self._resp = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        try:
            import httpx
            r = httpx.get(self.host + "/api/tags", timeout=0.8)
            return r.status_code == 200 and any(m.get("name") == self.model or m.get("model") == self.model for m in r.json().get("models", []))
        except Exception:
            return False

    def stream(self, model: str, system: str, messages: List[dict]) -> Iterator[str]:
        import httpx
        msgs = [{"role": "system", "content": system}] + [{"role": m["role"], "content": m["content"]} for m in messages]
        body = {"model": self.model, "messages": msgs, "stream": True, "think": False, "keep_alive": "30m",
                "options": {"num_predict": self.max_tokens, "temperature": 0.5}}
        with httpx.stream("POST", self.host + "/api/chat", json=body, timeout=httpx.Timeout(self.timeout, connect=2.0)) as r:
            with self._lock:
                self._resp = r
            if r.status_code != 200:
                raise RuntimeError(f"ollama HTTP {r.status_code}")
            try:
                for line in r.iter_lines():
                    if not line:
                        continue
                    d = json.loads(line)
                    piece = (d.get("message") or {}).get("content") or ""
                    if piece:
                        yield piece
                    if d.get("done"):
                        break
            finally:
                with self._lock:
                    self._resp = None

    def warm(self) -> None:
        """Load the model into memory in the background, so the first backup answer is not a 5-second cold start."""
        def go():
            try:
                import httpx
                httpx.post(self.host + "/api/generate", json={"model": self.model, "prompt": "", "keep_alive": "30m"}, timeout=30.0)
            except Exception:
                pass
        threading.Thread(target=go, daemon=True, name="backup-warm").start()

    def cancel(self) -> None:
        with self._lock:
            r = self._resp
        if r is not None:
            try:
                r.close()
            except Exception:
                pass
