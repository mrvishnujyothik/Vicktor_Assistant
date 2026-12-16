"""Conversation brain: instant local answers, Claude for everything else (if keyed), per persona."""
from __future__ import annotations

import datetime as dt
import time
import os
import re
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .personas import BASE_SYSTEM, PERSONAS, Persona

SYSTEM = BASE_SYSTEM
from .chunker import take  # noqa: E402

_SENT_END = re.compile(r"[.!?]+[\"')\]]*\s+")   # sentence boundary followed by whitespace


def load_env(path: Optional[Path] = None) -> None:
    path = path or Path(__file__).resolve().parents[2] / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


SPEECH_NOTE = (" Your input is the owner's speech passed through a speech recogniser, so it can contain mishearings "
               "(for example 'Victor' for Vicktor, 'wept' or 'V A P T' for VAPT, homophones, dropped words). Work out what "
               "they most plausibly meant from the conversation before answering, and answer that. If two readings are both "
               "plausible, or a message is marked [unsure], do not guess: ask one short question starting with 'Did you mean'.")
UNSURE_TAG = "[The speech recogniser was unsure about this message and may have misheard it.] "


class Responder:
    def __init__(self, model: str = "claude-haiku-5-5", client=None, now: Callable = dt.datetime.now,
                 persona: Optional[str] = None, persona_models: Optional[Dict[str, str]] = None,
                 address_as: Optional[str] = None, brain: str = "auto", persistent: bool = False, training=None):
        self.model, self.now = model, now
        self.persona_models = persona_models or {}
        self.address_as = address_as
        self.training = training
        self.persona: Optional[Persona] = PERSONAS.get(persona or "")
        self.history: List[dict] = []  # shared across personas so follow-ups survive a switch
        self.history_limit = 40        # messages (~20 turns) of memory for long conversations
        self.context_fn: Optional[Callable[[str], str]] = None   # per-turn prefix: shared memory, mood hint, voice mode
        self.on_brain: Optional[Callable[[bool, str], None]] = None  # (ok, detail): Claude reachable / not
        self.unsure_next = False       # set by the assistant when the recogniser doubted the next message
        self._seq = 0                  # every history message gets a number, so a warm Claude process knows what it has seen
        self.client = client
        self.brain_name = "injected" if client is not None else "none"
        if self.client is None and brain in ("auto", "cli") and shutil.which("claude"):
            from .claude_cli import ClaudeCodeClient      # uses your Claude subscription, no API credits
            self.client, self.brain_name = ClaudeCodeClient(persistent=persistent), "Claude subscription (Claude Code CLI)"
        if self.client is None and brain in ("auto", "api") and os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            self.client, self.brain_name = anthropic.Anthropic(), "Anthropic API"

    @property
    def uses_claude(self) -> bool:
        return self.client is not None

    def set_persona(self, key: Optional[str]) -> None:
        self.persona = PERSONAS.get(key or "")

    def phrase(self, key: str, default: str, **kw) -> str:
        p = self.persona
        a = f", {self.address_as}" if self.address_as else ""     # {a} = ", Master Vishnu" (or nothing)
        kw.setdefault("a", a)
        return (p.phrases[key] if p and key in p.phrases else default).format(**kw)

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
        self._remember(text, ans)
        return ans

    def reply_stream(self, text: str):
        """Yield the answer one sentence at a time. Local answers come out whole and instantly; Claude answers
        stream, so the first sentence can be spoken ~1 s after you stop talking. History is kept either way."""
        ans = self.local(text)
        if ans is not None or not self.client:
            full = ans if ans is not None else self.phrase(
                "nokey", "I heard you, but I can only answer basic questions until a Claude API key is set up.")
            self._remember(text, full)
            yield full
            return
        model, system = self._spec(self.persona)
        unsure, self.unsure_next = self.unsure_next, False
        ctx = ""
        if self.context_fn is not None:
            try:
                ctx = self.context_fn(text) or ""
            except Exception:
                ctx = ""
        msgs = self.history + [{"role": "user", "content": ctx + ((UNSURE_TAG + text) if unsure else text), "n": self._seq}]
        stream = getattr(self.client, "stream", None)
        if stream is None:                                  # SDK-style client without streaming support
            full = self._claude(text)
            self._remember(text, full)
            yield full
            return
        buf, full, first = "", "", True
        for attempt in (1, 2):                              # one safe retry, only if nothing has been spoken yet
            try:
                for delta in stream(model=model, system=system, messages=msgs):
                    buf += delta
                    while True:
                        got = take(buf, first)
                        if got is None:
                            break
                        sent, buf = got
                        first = False
                        full += sent + " "
                        yield sent
                if buf.strip():
                    full += buf.strip()
                    yield buf.strip()
                if self.on_brain:
                    self.on_brain(True, "")
                break
            except GeneratorExit:                           # user interrupted: keep what was said
                self._remember(text, full.strip() or "(interrupted)")
                raise
            except Exception as e:
                if attempt == 1 and not full and not buf:
                    time.sleep(0.4)
                    continue
                if self.on_brain:
                    self.on_brain(False, type(e).__name__)
                err = ("I can't reach Claude right now, so I can't answer that properly. Your conversation is kept, "
                       "and I'll try again when you ask.")
                full += err
                yield err
                break
        self._remember(text, full.strip())

    def _spec(self, p):
        """(model, system prompt) for a persona: also what a warm Claude process is keyed on."""
        model = (self.persona_models.get(p.key) if p else None) or (p.model if p and p.model else self.model)
        system = p.system if p else SYSTEM
        if self.address_as:
            system += f" Address the user as '{self.address_as}'."
        system += SPEECH_NOTE
        if self.training is not None:
            system += self.training.prompt_block()
        return model, system

    def warm(self) -> None:
        """Pre-start a Claude process per voice (no-op unless the client keeps persistent sessions)."""
        w = getattr(self.client, "warm", None)
        if w:
            w([self._spec(p) for p in PERSONAS.values()])

    def _remember(self, user: str, answer: str) -> None:
        n = self._seq
        self._seq += 2
        self.history += [{"role": "user", "content": user, "n": n}, {"role": "assistant", "content": answer, "n": n + 1}]
        self.history = self.history[-self.history_limit:]

    def cancel(self) -> None:
        c = getattr(self.client, "cancel", None)
        if c:
            c()

    def _claude(self, text: str) -> str:
        p = self.persona
        model = (self.persona_models.get(p.key) if p else None) or (p.model if p and p.model else self.model)
        system = p.system if p else SYSTEM
        if self.address_as:
            system += f" Address the user as '{self.address_as}'."
        try:
            msg = self.client.messages.create(
                model=model, max_tokens=p.max_tokens if p else 300, system=system,
                messages=self.history + [{"role": "user", "content": text}])
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip() or "Sorry, I have no answer."
        except Exception as e:
            return f"I couldn't reach Claude. {type(e).__name__}."
