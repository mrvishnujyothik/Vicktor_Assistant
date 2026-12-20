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
from backend.memory.store import strip_credentials
from .address import AddressPolicy
from .backup_brain import DEFAULT_PAUSE, OllamaClient, is_limit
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


_OPS = {"plus": "+", "minus": "-", "times": "*", "multiplied by": "*", "x": "*", "divided by": "/", "over": "/", "+": "+", "-": "-", "*": "*", "/": "/"}
_ARITH = re.compile(r"^(?:what(?:'s| is)?\s+|calculate\s+|how much is\s+)?(-?\d+(?:\.\d+)?)\s*(plus|minus|times|multiplied by|divided by|over|x|\+|-|\*|/)\s*(-?\d+(?:\.\d+)?)\s*\??$")


def _arithmetic(t: str) -> Optional[str]:
    """Two-number sums answered by plain code (no model, no tokens). Anything longer or odder goes to Claude."""
    m = _ARITH.match(t.strip())
    if not m:
        return None
    a, op, b = float(m.group(1)), _OPS[m.group(2)], float(m.group(3))
    if op == "/" and b == 0:
        return "That can't be divided by zero."
    r = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[op]
    if abs(r) > 1e15:
        return None
    text = str(int(r)) if r == int(r) else f"{r:.4f}".rstrip("0").rstrip(".")
    return f"{text}."


class Responder:
    def __init__(self, model: str = "claude-haiku-5-5", client=None, now: Callable = dt.datetime.now,
                 persona: Optional[str] = None, persona_models: Optional[Dict[str, str]] = None,
                 address_as: Optional[str] = None, brain: str = "auto", persistent: bool = False, training=None,
                 address_every: int = 10, self_knowledge: Optional[Callable[[], str]] = None):
        self.model, self.now = model, now
        self.persona_models = persona_models or {}
        self.address_as = address_as
        self.address = AddressPolicy(address_as, every=address_every)
        self.training = training
        self.self_knowledge = self_knowledge
        self.persona: Optional[Persona] = PERSONAS.get(persona or "")
        self.history: List[dict] = []  # shared across personas so follow-ups survive a switch
        self.history_limit = 40        # messages (~20 turns) of memory for long conversations
        self.context_fn: Optional[Callable[[str], str]] = None   # per-turn prefix: shared memory, mood hint, voice mode
        self.on_brain: Optional[Callable[[bool, str], None]] = None  # (ok, detail): Claude reachable / not
        self.unsure_next = False       # set by the assistant when the recogniser doubted the next message
        self._seq = 0                  # every history message gets a number, so a warm Claude process knows what it has seen
        self.client = client
        self.brain_name = "injected" if client is not None else "none"
        # backup when Claude is limited: lighter Claude model first, then a small local model (announced, never passed off as Claude)
        self.backup = None
        self.backup_name = ""
        self.limited_until = 0.0
        self.skip_claude_next = False                   # the assistant's own daily cap: use the backup (or say so) for this one
        self.on_backup: Optional[Callable[[bool, str], None]] = None     # (active, detail) for the dashboard
        self._backup_on = False
        self.clock_time = time.time
        self._local_turn = False
        self._own_phrase = ""
        self.local_brain = False                        # True when a small model on this Mac is the main brain and Claude is not used at all
        if brain == "local":
            brain = "none"                              # no Claude process or key is ever looked for
        if self.client is None and brain in ("auto", "cli") and shutil.which("claude"):
            from .claude_cli import ClaudeCodeClient      # uses your Claude subscription, no API credits
            self.client, self.brain_name = ClaudeCodeClient(persistent=persistent), "Claude subscription (Claude Code CLI)"
        if self.client is None and brain in ("auto", "api") and os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            self.client, self.brain_name = anthropic.Anthropic(), "Anthropic API"

    @property
    def uses_claude(self) -> bool:
        return self.client is not None and not self.local_brain

    def _compact_system(self) -> str:
        """A short instruction for the small local model: who it is, how it sounds, and to keep it brief."""
        p = self.persona
        tone = ("Speak like a stern, formal, commanding scientist-king: confident and brief. Refer to yourself as Doom."
                if p and p.key == "doom" else "Speak like a calm, polite, quietly witty British butler.")
        return (f"You are {p.label if p else 'Vicktor'}, a voice assistant. Your answer is spoken aloud: plain sentences, no markdown, no lists. "
                f"Answer in one or two short sentences. {tone} If you do not know something, say so briefly.")

    def use_local_brain(self) -> bool:
        """Make the local model the main brain (Claude not used at all). False if the local model is not available."""
        if self.backup is None or not self.backup.available():
            return False
        self.client, self.local_brain = self.backup, True
        self.brain_name = f"local model on this Mac ({self.backup_name})"
        return True

    def set_persona(self, key: Optional[str]) -> None:
        self.persona = PERSONAS.get(key or "")

    def phrase(self, key: str, default: str, **kw) -> str:
        p = self.persona
        kw.setdefault("a", self.address.for_phrase(key))       # {a} = ", Master Vishnu" now and then, usually nothing
        return (p.phrases[key] if p and key in p.phrases else default).format(**kw)

    def local(self, text: str) -> Optional[str]:
        t = re.sub(r"[^\w\s']", " ", text.lower()).strip()
        n = self.now()
        if not t:
            return self.phrase("empty", "Yes? I'm listening.")
        calc = _arithmetic(t)
        if calc is not None:
            return calc
        if re.search(r"\bwhat('?s| is) the time\b|\bwhat time\b|\bcurrent time\b", t):
            return self.phrase("time", "It's {t}.", t=n.strftime("%-I:%M %p"))
        if re.search(r"\b(what('?s| is) (the )?(date|day)|today'?s date|what day)\b", t):
            return self.phrase("date", "Today is {d}.", d=n.strftime("%A, %B %-d"))
        if re.search(r"^(hi|hello|hey|good (morning|afternoon|evening))\b", t):
            return self.phrase("hello", "Hello. How can I help?")
        if re.search(r"\bhow are you\b", t):
            return self.phrase("how", "I am well. What do you need?")
        if re.search(r"\b(who are you|your name)\b", t):
            return self.phrase("who", "I'm Vicktor, your personal voice assistant.")
        if re.search(r"^(thanks|thank you)\b", t):
            return self.phrase("thanks", "You're welcome.")
        return None

    def reply(self, text: str) -> str:
        self.address.new_reply()
        ans = self.local(text)
        if ans is None:
            ans = self.address.clean(self._claude(text)) if self.client else self.phrase(
                "nokey", "I heard you, but I can only answer basic questions until a Claude API key is set up.")
        self._remember(text, ans)
        return ans

    def reply_stream(self, text: str):
        """The streamed answer, with the user's title kept to the rare moments where it sounds natural (see AddressPolicy).
        Canned phrases already decided that when they were built; sentences from Claude or the backup are checked here."""
        self.address.new_reply()
        self._local_turn = False
        self._own_phrase = ""
        for sent in self._reply_stream_raw(text):
            yield sent if (self._local_turn or sent == self._own_phrase) else self.address.clean(sent)

    def _reply_stream_raw(self, text: str):
        """Yield the answer one sentence at a time. Local answers come out whole and instantly; Claude answers
        stream, so the first sentence can be spoken ~1 s after you stop talking. History is kept either way."""
        ans = self.local(text)
        if ans is not None or not self.client:
            self._local_turn = True
            full = ans if ans is not None else self.phrase(
                "nokey", "I heard you, but I can only answer basic questions until a Claude API key is set up.")
            self._remember(text, full)
            yield full
            return
        model, system = self._spec(self.persona)
        if self.local_brain:
            system = self._compact_system()                 # a 2-billion-parameter model chokes on pages of instructions
        unsure, self.unsure_next = self.unsure_next, False
        ctx = ""
        if self.context_fn is not None and not self.local_brain:
            try:
                ctx = self.context_fn(text) or ""
            except Exception:
                ctx = ""
        text = strip_credentials(text)                      # a key spoken or pasted aloud never reaches Claude
        recent = self.history[-6:] if self.local_brain else self.history       # the small model only needs the last few turns
        msgs = recent + [{"role": "user", "content": ctx + ((UNSURE_TAG + text) if unsure else text), "n": self._seq}]
        stream = getattr(self.client, "stream", None)
        if stream is None:                                  # SDK-style client without streaming support
            full = self._claude(text)
            self._remember(text, full)
            yield full
            return
        buf, full, first = "", "", True
        paused = self.clock_time() < self.limited_until or self.skip_claude_next
        capped, self.skip_claude_next = self.skip_claude_next, False
        if paused and self.backup is not None and self.backup.available():
            for sent in self._backup_stream(msgs, system, cap=capped):       # Claude is resting: go straight to the backup
                full += sent + " "
                yield sent
            self._remember(text, full.strip())
            return
        if paused and (capped or self.clock_time() < self.limited_until) and self.backup is None:
            self._local_turn = True
            msg = self._unavailable(capped)
            self._remember(text, msg)
            yield msg
            return
        lite_tried, attempt = False, 0
        while attempt < 3:
            attempt += 1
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
                if self._backup_on:
                    self._backup_on = False
                    if self.on_backup:
                        self.on_backup(False, "Claude is available again")
                break
            except GeneratorExit:                           # user interrupted: keep what was said
                self._remember(text, full.strip() or "(interrupted)")
                raise
            except Exception as e:
                limited = is_limit(e)
                if limited:
                    self.limited_until = self.clock_time() + (getattr(e, "retry_after", None) or DEFAULT_PAUSE)
                nothing_said = not full and not buf
                if limited and nothing_said and model != self.model and not lite_tried:
                    lite_tried, model = True, self.model    # Doom's big model is out of allowance: Claude's lighter model, still Claude
                    self.limited_until = 0.0                # only the big model is known to be limited
                    if self.on_backup:
                        self.on_backup(True, "lighter Claude model")
                    continue
                if limited and nothing_said and self.backup is not None and self.backup.available():
                    for sent in self._backup_stream(msgs, system):
                        full += sent + " "
                        yield sent
                    if self.on_brain:
                        self.on_brain(False, "usage limit")
                    break
                if attempt == 1 and nothing_said and not limited:
                    time.sleep(0.4)
                    continue
                if self.on_brain:
                    self.on_brain(False, "usage limit" if limited else type(e).__name__)
                err = self._unavailable(False, limited)
                full += err
                yield err
                break
        self._remember(text, full.strip())

    def _unavailable(self, capped: bool, limited: bool = True) -> str:
        if capped:
            return "I've reached the daily Claude limit you set, so I can only do local commands until tomorrow."
        if limited:
            mins = max(1, int((self.limited_until - self.clock_time()) / 60))
            return (f"Claude's usage limit has been reached, so I can't answer that properly. Mac commands still work. "
                    f"I'll try Claude again in about {mins} minutes.")
        return ("I can't reach Claude right now, so I can't answer that properly. Your conversation is kept, "
                "and I'll try again when you ask.")

    def _backup_stream(self, msgs, system, cap: bool = False):
        """Answer from the local backup model, saying first (once per episode) that it is the backup, not Claude."""
        warm = getattr(self.backup, "warm", None)
        if warm and not self._backup_on:
            warm()                                          # loads while the announcement is spoken
        if not self._backup_on:
            self._backup_on = True
            if self.on_backup:
                self.on_backup(True, self.backup_name)
            self._own_phrase = self.phrase("capped" if cap else "limit",
                              ("The daily Claude limit you set is reached{a}, so my local backup brain is answering. It's smaller, so keep it simple."
                               if cap else "Claude's allowance is used up{a}, so I'll answer from my local backup brain until it renews. "
                                           "It's smaller, so keep it simple."))
            yield self._own_phrase
        buf, first = "", True
        for delta in self.backup.stream(self.backup_name, system + " You are the local backup assistant: keep answers to one or two short sentences.", msgs):
            buf += delta
            while True:
                got = take(buf, first)
                if got is None:
                    break
                sent, buf = got
                first = False
                yield sent
        if buf.strip():
            yield buf.strip()

    def use_backup(self, client=None, model: str = "qwen3.5:2b") -> bool:
        """Enable the local backup brain if Ollama has the model. Returns whether it is usable now."""
        self.backup = client or OllamaClient(model)
        self.backup_name = model
        return bool(self.backup.available())

    def _spec(self, p):
        """(model, system prompt) for a persona: also what a warm Claude process is keyed on."""
        model = (self.persona_models.get(p.key) if p else None) or (p.model if p and p.model else self.model)
        system = p.system if p else SYSTEM
        if self.address_as:
            system += (f" The user's title is '{self.address_as}'. Do not use it in ordinary replies: leave it out of almost every "
                       f"answer, and never put it at the start or end of a sentence by habit. Only the first greeting of a "
                       f"conversation, or a moment that is formal or emotional, calls for it. Do not repeat it within a few replies.")
        system += SPEECH_NOTE
        if self.training is not None:
            system += self.training.prompt_block()
        if self.self_knowledge is not None:
            try:
                system += self.self_knowledge()
            except Exception:                              # noqa: BLE001  (never let the note break an answer)
                pass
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
        for client in (self.client, self.backup):
            c = getattr(client, "cancel", None)
            if c:
                c()

    def _claude(self, text: str) -> str:
        p = self.persona
        model = (self.persona_models.get(p.key) if p else None) or (p.model if p and p.model else self.model)
        system = p.system if p else SYSTEM
        if self.address_as:
            system += f" The user's title is '{self.address_as}'; use it only rarely."
        try:
            msg = self.client.messages.create(
                model=model, max_tokens=p.max_tokens if p else 300, system=system,
                messages=self.history + [{"role": "user", "content": text}])
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip() or "Sorry, I have no answer."
        except Exception as e:
            return f"I couldn't reach Claude. {type(e).__name__}."
