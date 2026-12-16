"""How often the assistants use your name or title.

A person does not say "Master Vishnu" in every sentence. This keeps the title for the first greeting of a conversation and
the odd moment after that, and removes it from everything else, whether the words came from a canned phrase or from Claude
(a prompt can only ask Claude to be sparing; this enforces it)."""
from __future__ import annotations

import re
import time
from typing import Callable, Optional

GREETING_KEYS = {"hello", "ready"}          # the places where a title sounds natural


class AddressPolicy:
    def __init__(self, name: Optional[str], every: int = 10, idle_s: float = 1800.0, clock: Callable[[], float] = time.time):
        self.name = (name or "").strip()
        self.every, self.idle_s, self.clock = max(1, int(every)), idle_s, clock
        self.since = 10 ** 6            # replies since the title was last spoken (huge: the first greeting may use it)
        self.last_t = 0.0
        self.used = 0                   # how many times it has been spoken (for the diagnostics)
        self.replies = 0
        self._rx = re.compile(r"(?:,\s*|\s+)?\b" + re.escape(self.name) + r"\b\s*(?=[,.!?;:]|$|\s)", re.I) if self.name else None
        self._lead = re.compile(r"^\s*" + re.escape(self.name) + r"\s*[,.:]\s*", re.I) if self.name else None

    def new_reply(self) -> None:
        self.since += 1
        self.replies += 1

    def _allowed(self, key: Optional[str] = None) -> bool:
        if not self.name:
            return False
        if self.clock() - self.last_t > self.idle_s:
            return True                                            # the first words after a long gap: a greeting is natural
        return self.since >= (self.every // 2 if key in GREETING_KEYS else self.every)

    def mark(self) -> None:
        self.since, self.last_t = 0, self.clock()
        self.used += 1

    def for_phrase(self, key: Optional[str] = None) -> str:
        """The ', Master Vishnu' that a canned phrase may carry: empty most of the time."""
        if self._allowed(key):
            self.mark()
            return f", {self.name}"
        return ""

    def clean(self, text: str, key: Optional[str] = None) -> str:
        """Remove the title from `text` unless it is allowed now (then keep only its first appearance)."""
        if self._rx is None or not self._rx.search(text):
            return text
        if self._allowed(key):
            self.mark()
            first = self._rx.search(text)
            return text[:first.end()] + self._rx.sub("", text[first.end():])
        out = self._lead.sub("", text, count=1) if self._lead else text
        out = self._rx.sub("", out)
        out = re.sub(r"\s+([,.!?;:])", r"\1", out)
        out = re.sub(r"\s{2,}", " ", out).strip()
        return (out[:1].upper() + out[1:]) if out else out
