"""Conversation brain for Phase 3: instant local answers, Claude for everything else (if keyed)."""
from __future__ import annotations

import datetime as dt
import os
import re
from pathlib import Path
from typing import Callable, List, Optional

SYSTEM = ("You are Vicktor, a concise personal voice assistant. Your replies are spoken aloud: "
          "use plain sentences, no markdown, no lists, at most three short sentences unless asked for more. "
          "You cannot yet operate the computer or run code; say so if asked.")


def load_env(path: Optional[Path] = None) -> None:
    path = path or Path(__file__).resolve().parents[2] / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


class Responder:
    def __init__(self, model: str = "claude-haiku-5-5", client=None, now: Callable = dt.datetime.now):
        self.model, self.now = model, now
        self.history: List[dict] = []  # short-term context for follow-ups
        self.client = client
        if self.client is None and os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            self.client = anthropic.Anthropic()

    @property
    def uses_claude(self) -> bool:
        return self.client is not None

    def local(self, text: str) -> Optional[str]:
        t = re.sub(r"[^\w\s']", " ", text.lower()).strip()
        n = self.now()
        if not t:
            return "Yes? I'm listening."
        if re.search(r"\bwhat('?s| is) the time\b|\bwhat time\b|\bcurrent time\b", t):
            return f"It's {n.strftime('%-I:%M %p')}."
        if re.search(r"\b(what('?s| is) (the )?(date|day)|today'?s date|what day)\b", t):
            return f"Today is {n.strftime('%A, %B %-d')}."
        if re.search(r"^(hi|hello|hey|good (morning|afternoon|evening))\b", t):
            return "Hello. How can I help?"
        if re.search(r"\bhow are you\b", t):
            return "All systems running smoothly. What do you need?"
        if re.search(r"\b(who are you|your name)\b", t):
            return "I'm Vicktor, your personal voice assistant."
        if re.search(r"^(thanks|thank you)\b", t):
            return "You're welcome."
        return None

    def reply(self, text: str) -> str:
        ans = self.local(text)
        if ans is None:
            ans = self._claude(text) if self.client else (
                "I heard you, but I can only answer basic questions until a Claude API key is set up.")
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": ans}]
        self.history = self.history[-12:]
        return ans

    def _claude(self, text: str) -> str:
        try:
            msg = self.client.messages.create(
                model=self.model, max_tokens=300, system=SYSTEM,
                messages=self.history + [{"role": "user", "content": text}])
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip() or "Sorry, I have no answer."
        except Exception as e:
            return f"I couldn't reach Claude. {type(e).__name__}."
