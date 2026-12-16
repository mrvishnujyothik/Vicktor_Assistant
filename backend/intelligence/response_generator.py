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


PERSONAS = {
    "doom": {
        "system": ("Speak as Vicktor in the manner of a ruthless, imperious, armoured monarch-scientist: "
                   "regal, menacing, theatrical, supremely confident. Refer to yourself as 'Doom' in the third "
                   "person, address the user as 'you' or occasionally 'my subject'. Stay genuinely helpful and "
                   "accurate; never be abusive or demeaning toward the user, and stay in character without "
                   "adding stage directions."),
        "empty": "Doom is listening. Speak.",
        "time": "Doom permits you to know the hour. It is {t}.",
        "date": "Mark it well. Today is {d}.",
        "hello": "Doom acknowledges you. State your purpose.",
        "how": "Doom is always at full strength. What is your request?",
        "who": "I am Vicktor. Doom. Your servant in name, your master in intellect.",
        "thanks": "Gratitude is noted. Doom is generous.",
        "nokey": "Doom hears you, but without the Claude key, Doom's reach is limited to simple matters.",
        "ready": "Doom is ready.",
        "sleep": "Very well. Summon Doom when you require him.",
    },
}


def load_env(path: Optional[Path] = None) -> None:
    path = path or Path(__file__).resolve().parents[2] / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


class Responder:
    def __init__(self, model: str = "claude-haiku-5-5", client=None, now: Callable = dt.datetime.now,
                 persona: Optional[str] = None):
        self.model, self.now = model, now
        self.persona = PERSONAS.get(persona or "")
        self.history: List[dict] = []  # short-term context for follow-ups
        self.client = client
        if self.client is None and os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            self.client = anthropic.Anthropic()

    @property
    def uses_claude(self) -> bool:
        return self.client is not None

    def phrase(self, key: str, default: str, **kw) -> str:
        return (self.persona[key] if self.persona and key in self.persona else default).format(**kw)

    def local(self, text: str) -> Optional[str]:
        t = re.sub(r"[^\w\s']", " ", text.lower()).strip()
        n = self.now()
        if not t:
            return self.phrase("empty", "Yes? I'm listening.")
        if re.search(r"\bwhat('?s| is) the time\b|\bwhat time\b|\bcurrent time\b", t):
            return self.phrase("time", "It's {t}.", t=n.strftime("%-I:%M %p"))
        if re.search(r"\b(what('?s| is) (the )?(date|day)|today'?s date|what day)\b", t):
            return self.phrase("date", "Today is {d}.", d=n.strftime("%A, %B %-d"))
        if re.search(r"^(hi|hello|hey|good (morning|afternoon|evening))\b", t):
            return self.phrase("hello", "Hello. How can I help?")
        if re.search(r"\bhow are you\b", t):
            return self.phrase("how", "All systems running smoothly. What do you need?")
        if re.search(r"\b(who are you|your name)\b", t):
            return self.phrase("who", "I'm Vicktor, your personal voice assistant.")
        if re.search(r"^(thanks|thank you)\b", t):
            return self.phrase("thanks", "You're welcome.")
        return None

    def reply(self, text: str) -> str:
        ans = self.local(text)
        if ans is None:
            ans = self._claude(text) if self.client else self.phrase(
                "nokey", "I heard you, but I can only answer basic questions until a Claude API key is set up.")
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": ans}]
        self.history = self.history[-12:]
        return ans

    def _claude(self, text: str) -> str:
        try:
            msg = self.client.messages.create(
                model=self.model, max_tokens=300,
                system=SYSTEM + (" " + self.persona["system"] if self.persona else ""),
                messages=self.history + [{"role": "user", "content": text}])
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip() or "Sorry, I have no answer."
        except Exception as e:
            return f"I couldn't reach Claude. {type(e).__name__}."
