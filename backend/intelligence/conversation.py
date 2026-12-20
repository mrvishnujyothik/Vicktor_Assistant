"""Human conversation behaviour: how people really talk, and how a listener keeps up.

Four independent, testable pieces (the real-time audio, streaming STT, echo handling and TTS already live in
`backend/voice`; Claude stays the one reasoning engine):

* SpeechPatternProcessor — fillers, stutters, self-corrections ("open Chrome, no wait, Safari"), false starts,
  half-finished sentences, "hold on" / "go ahead", complaints ("I already told you").
* ConversationState — topics (active / suspended), what the assistant was saying when interrupted, decisions,
  rejected options, preferences repeated, reference hints for "that / it / the other one"; builds a compact note
  for Claude instead of re-sending the whole conversation.
* ConversationStateMachine — the 18 event-driven states, safe to drive from many threads.
* speech_ready — turns an answer into something that sounds natural when spoken (no markdown, URLs or code read aloud).

Everything here is deterministic (regexes and bookkeeping), so it is fast and tested. It makes honest guesses and
passes them to Claude as *hints*; it never executes anything itself.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional

# ---------------------------------------------------------------------------------------------- style note
STYLE_NOTE = (
    " Talk like a person in a conversation, not a document: answer simple things in one short sentence; never restate what the "
    "user already told you (their devices, their project) or repeat an earlier answer; when they change their mind just confirm "
    "the final choice briefly ('TypeScript it is.'); when they are frustrated, own the miss in one sentence ('You're right, I "
    "missed that.') and use what they already said; ask at most one short question, and only when a reference is truly "
    "ambiguous. You do not change modes, voices, settings or devices yourself, so never say you did. The conversation note in "
    "square brackets before a message is private context: never read it out.")

# ---------------------------------------------------------------------------------------------- patterns
_FILLER = re.compile(r"(?:(?<=\s)|^)(?:um+|uh+|uhm+|erm+|er|hmm+|mm+|mhm|ah+)\b[,.…]*\s*", re.I)
_FILLER_PHRASE = re.compile(r",\s*(?:you know|like|i mean|sort of|kind of)\s*,", re.I)
_LEAD_FILLER = re.compile(r"^(?:(?:so|well|okay so|ok so|right|alright|and)\b[,.]?\s+)+", re.I)
EMPHASIS = {"really", "very", "so", "much", "no", "more", "much more", "please", "yes", "ok", "okay", "many", "too", "super", "just"}
_STUTTER = re.compile(r"\b(\w+)(?:[\s,]+\1\b)+", re.I)

_CORR_MARK = (r"no[, ]+wait|wait[, ]+no|no[, ]+actually|oh[, ]+sorry|sorry[, ]+i (?:meant|mean)|i meant|scratch that|"
              r"make that|or rather|rather|sorry|actually|i mean|no[,.]|no")
_CORR = re.compile(rf"(?P<pre>.*?)(?:(?<=[.!?,;…—–-])\s*|\s+)(?:{_CORR_MARK})[,.]?\s+(?P<post>\S.*)$", re.I | re.S)
_NO_WAIT = re.compile(r"\bno[, ]+wait\b|\bwait[, ]+no\b|\bscratch that\b|\bsorry[, ]+i (?:meant|mean)\b", re.I)
_CMD_VERBS = {"open", "close", "make", "use", "send", "create", "set", "switch", "play", "search", "find", "show", "take", "write",
              "run", "check", "fix", "start", "stop", "call", "schedule", "remind", "type", "add", "delete", "go", "let's", "lets",
              "tell", "explain", "build", "install", "pause", "turn", "text", "email", "look", "read", "list", "give", "pull", "push"}
_DETERMINERS = {"the", "a", "an", "my", "our", "this", "that", "your", "his", "her", "their"}
_GENERIC = {"browser", "app", "application", "program", "window", "tab", "page", "file", "folder", "document", "project", "one"}
_PREPS = {"to", "for", "on", "in", "at", "with", "of", "from", "by", "into", "as"}

_ABANDON = re.compile(r"^(?P<frag>.{0,80}?)\s*(?:\.\.\.|…|—|--|–)\s*(?:um+\s*,?\s*)?(?:(?:no|wait|actually|oh|sorry)[, ]+)*"
                      r"(?P<kw>before that|but first|first|instead|actually|wait|no)?[, ]*(?P<rest>\S.*)$", re.I | re.S)
_DANGLING_END = re.compile(r"\b(?:and|so|but|because|then|also|or|like|plus|if|when|which|to|with|the|a|an|my|your|of|about|into|from|"
                           r"is|are|was|can you|could you|what if we|what if|i was|let's|lets)\s*$", re.I)    # words a finished sentence does not end on
_ELLIPSIS_END = re.compile(r"(?:\.\.\.|…|—|--|–|-)\s*$")
_OPENERS = re.compile(r"^(?:can you|could you|would you|will you|please|i was thinking(?: about)?|what if we|what if|actually,? i wanted to|"
                      r"the problem is|i want to|i wanna|i need to|let's|lets|we should|maybe we|how about)\b[\w\s']{0,22}$", re.I)
_HOLD = re.compile(r"^(?:wait|hold on|hold up|hang on|one (?:sec|second|moment|minute)|give me a (?:sec|second|moment|minute)|"
                   r"just a (?:sec|second|moment|minute)|let me think|let me see|thinking)\b[\s,.!]*(?:a (?:sec|second|moment|minute))?[\s.!]*$", re.I)
_RESUME = re.compile(r"^(?:ok(?:ay)?[, ]+)?(?:go ahead|go on|carry on|keep going|continue|resume|proceed|you can go on)\b|"
                     r"\blet'?s (?:continue|carry on|get back)|\bback to (?:what|where|the)\b|\bwhere were we\b|\bcontinue (?:what|with|from)\b|"
                     r"\bpick (?:it )?up where\b", re.I)
_COMPLAINT = re.compile(r"^(?:no[, ]+no|i (?:already )?(?:told|said)|i've (?:already )?(?:told|said|explained)|i have (?:already )?(?:told|said|explained)|"
                        r"that'?s not what i (?:meant|said|asked)|not that|you (?:didn'?t|did not) (?:listen|hear|understand)|i said)\b", re.I)
_TOPIC_CHANGE = re.compile(r"^(?:ok(?:ay)?[, ]+)?(?:forget (?:that|it|about it)(?: for now)?|never ?mind (?:that|it)(?: for now)?|leave (?:that|it)(?: for now)?|"
                           r"drop (?:that|it)|by the way|btw|different (?:question|topic)|unrelated(?: question)?|change of subject|on another note|"
                           r"new topic|something else|let'?s (?:talk about|switch to|move on to)(?: something else)?)\b[,.!:]*\s*", re.I)
_ADD = re.compile(r"^(?:also|and also|plus|oh and|one more thing|add to that|and one more|another thing)\b", re.I)
_CLARIFY = re.compile(r"^(?:where|which|what do you mean|how come|how exactly|why|exactly|you mean|meaning|what exactly|when exactly|who)\b", re.I)
_REFERENCE = re.compile(r"\b(?:that|it|this|those|these|them|the (?:previous|last|earlier|other|second|first|third|same)(?: one)?|same (?:thing|way|as before|issue)|"
                        r"like (?:before|the (?:previous|last) one)|the one (?:we|you)|my previous|earlier version)\b", re.I)
_PREF = re.compile(r"\b(?:i (?:prefer|like|want|need|always want|only want)|always|never|don'?t (?:ever )?(?:use|say|call|explain|give|ask)|"
                   r"keep it|be more|stop (?:using|saying|asking))\b[^.?!]{3,70}", re.I)
_DECISION = re.compile(r"\b(?:let'?s (?:use|go with|do|build|make)|we(?:'ll| will| decided to| should) (?:use|go with|build|make)|"
                       r"i(?:'ll| will) (?:use|go with)|go with|we decided|decision is|final(?:ly)?[, ]+(?:use|go))\b[^.?!]{3,70}", re.I)
_REJECT = re.compile(r"\b(?:don'?t use|not using|skip|no need for|drop the|instead of|rather than|not [a-z]+, (?:use|but))\b[^.?!]{3,60}", re.I)


@dataclass
class Cleaned:
    text: str                              # what to act on / ask Claude: fillers and superseded wording removed
    original: str
    kind: str = "normal"                   # cancel|pause|correct|replace|add|side_question|change_topic|clarify|resume|normal
    corrected: bool = False
    superseded: List[str] = field(default_factory=list)   # wording the speaker took back
    deferred: List[str] = field(default_factory=list)     # an abandoned/postponed request: remembered, never executed
    incomplete: bool = False               # the sentence is clearly unfinished: wait, do not act
    hold: bool = False                     # "wait" / "hold on"
    resume: bool = False                   # "go ahead" / "let's continue"
    complaint: bool = False                # "I already told you"
    topic_change: bool = False
    emphasis: bool = False
    fillers: int = 0


class SpeechPatternProcessor:
    """Understands the speaker's *intended* sentence from how it was actually spoken."""

    def process(self, text: str, *, final: bool = True) -> Cleaned:
        orig = " ".join((text or "").split())
        out = Cleaned(text=orig, original=orig)
        if not orig:
            return out
        t = orig
        out.incomplete = self._incomplete(t)
        # 1) abandoned first attempt:  "Can you create a... actually, before that, check my project."
        m = _ABANDON.match(t)
        if m and self._incomplete(m.group("frag") + " ") or (m and m.group("kw") and len(m.group("frag").split()) <= 9
                                                              and _OPENERS.match(m.group("frag").strip() or "x")):
            frag, rest = m.group("frag").strip(" ,"), m.group("rest").strip()
            if frag and len(rest.split()) >= 2:
                out.deferred.append(frag)
                t, out.incomplete = rest, self._incomplete(rest)
                out.corrected = True
        # 2) fillers and stutters
        n0 = len(t.split())
        t = _FILLER_PHRASE.sub(",", t)
        t = _FILLER.sub("", t)
        t = _LEAD_FILLER.sub("", t) if len(t.split()) > 3 else t
        out.fillers = max(0, n0 - len(t.split()))

        def stutter(m):
            w = m.group(1).lower()
            if w in EMPHASIS or w in {"no", "yes", "very", "really"}:
                out.emphasis = True
                return m.group(0)
            return m.group(1)                                # "the the" is the recogniser or a stumble, not two words
        t = _STUTTER.sub(stutter, t)
        # 3) self-correction (applied left to right, at most three times)
        for _ in range(3):
            c = self._correct(t)
            if c is None:
                break
            t, old = c
            out.corrected = True
            out.superseded.append(old)
        t = " ".join(t.split()).strip(" ,")
        # 4) things said *about* the conversation
        bare = re.sub(r"[^\w\s']", " ", t.lower()).strip()
        tc = _TOPIC_CHANGE.match(t)
        if tc:
            out.topic_change = True
            t = t[tc.end():].strip() or ""
        if _HOLD.match(t):
            out.hold = True
        if _RESUME.search(bare):
            out.resume = True
        if _COMPLAINT.match(bare):
            out.complaint = True
        out.text = t
        out.kind = self.classify(out)
        return out

    # ---- helpers
    @staticmethod
    def _incomplete(t: str) -> bool:
        s = t.strip()
        if not s:
            return False
        if _ELLIPSIS_END.search(s):
            return True
        if re.search(r"[.?!]['\")]*$", s):
            return False
        return bool(_DANGLING_END.search(s)) or bool(_OPENERS.match(s)) or bool(re.match(r"^(?:open|close|call|text|send|find|play|make|create|set)$", s, re.I))

    @staticmethod
    def _correct(t: str):
        """Apply one correction marker; returns (new_text, superseded_wording) or None."""
        m = _CORR.match(t)
        if not m:
            return None
        pre, post = m.group("pre").strip(" ,.;…—–-"), m.group("post").strip()
        mark = t[len(m.group("pre")):len(t) - len(post)].lower()
        loose = not re.search(r"[.!?,;…—–-]", t[max(0, len(m.group("pre")) - 1):len(m.group("pre")) + 1]) and not _NO_WAIT.search(mark)
        post_words = post.rstrip(".?! ").split()
        if not pre or not post_words:
            return None
        if pre.lower() in {"no", "wait", "ok", "okay", "yes", "well", "so", "oh", "hmm", "um", "uh"}:
            return None                                       # "No, no, that's not what I meant" is a complaint, not a correction
        if mark.strip(" ,.") == "no" and (loose or pre.split()[0].lower() not in _CMD_VERBS):
            return None                                       # a bare "no" only retracts an instruction ("make it blue, no black")
        if loose and ("actually" in mark or "rather" in mark or "i mean" in mark or "sorry" in mark) and len(post_words) > 5:
            return None                                       # "I actually like it because ..." is not a correction
        pre_words = pre.split()
        if post_words[0].lower() in _CMD_VERBS:               # a whole new instruction: it replaces the old one
            return post, pre
        if len(pre_words) <= 1:
            return post, pre
        post_words = re.split(r"\s+(?:would|will|should|might|could|is|are)\b", " ".join(post_words), maxsplit=1)[0].split() or post_words
        k = 1                                                 # a swapped detail: replace the last slot only
        if len(post_words) == 1 and len(pre_words) >= 2 and pre_words[-1].lower() in _GENERIC:
            k = 2                                             # "the Chrome browser, I mean Safari"
        if post_words[0].lower() in _DETERMINERS:
            for i in range(len(pre_words) - 1, -1, -1):
                if pre_words[i].lower() in _PREPS:
                    k = len(pre_words) - 1 - i
                    break
        new = " ".join(pre_words[:-k] + post_words)
        return new, " ".join(pre_words[-k:]) if k else pre

    @staticmethod
    def classify(c: Cleaned) -> str:
        bare = re.sub(r"[^\w\s']", " ", c.text.lower()).strip()
        if c.hold:
            return "pause"
        if re.match(r"^(?:cancel|never ?mind|forget it|drop it|scrap that)\b", bare) and not c.topic_change:
            return "cancel"
        if c.resume:
            return "resume"
        if c.topic_change:
            return "change_topic"
        if c.corrected or c.complaint:
            return "correct"
        if _ADD.match(bare):
            return "add"
        if _CLARIFY.match(bare) and len(bare.split()) <= 6:
            return "clarify"
        if re.match(r"^(?:what|when|who|how|why|where|which|is|are|do|does)\b", bare) and len(bare.split()) <= 12:
            return "side_question"
        return "normal"


# ---------------------------------------------------------------------------------------------- state
@dataclass
class Topic:
    title: str
    opened: float
    last_user: str = ""
    last_assistant: str = ""
    status: str = "active"                 # active | suspended
    unfinished: str = ""                   # what the assistant was in the middle of saying when it was cut off
    deferred: List[str] = field(default_factory=list)


class ConversationState:
    """Layers 1, 2, 4 and 5 of the conversation memory (long-term memory is `backend/memory`, user-approved only)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time):
        self.clock, self.wall = clock, wall
        self.lock = threading.RLock()
        self.topics: List[Topic] = []
        self.turns: Deque[tuple] = deque(maxlen=24)        # (who, text, t) — recent turns, trimmed; older ones live on as topics/decisions
        self.decisions: Deque[str] = deque(maxlen=8)
        self.rejected: Deque[str] = deque(maxlen=6)
        self.prefs: Dict[str, int] = {}
        self.said: List[str] = []                          # sentences of the reply being spoken right now
        self.interrupted: Optional[Dict] = None
        self.last: Optional[Cleaned] = None
        self.device_changed_at = -1e9
        self.env: Callable[[], Dict] = lambda: {}
        self.reply_active = False

    # ---- topics
    @property
    def topic(self) -> Optional[Topic]:
        for t in reversed(self.topics):
            if t.status == "active":
                return t
        return None

    @staticmethod
    def _title(text: str) -> str:
        words = re.sub(r"[^\w\s'-]", "", text).split()
        return " ".join(words[:9]) or "conversation"

    TOPIC_IDLE_S = 600.0                    # a topic nobody has touched for ten minutes is over

    def user_turn(self, c: Cleaned) -> None:
        with self.lock:
            now = self.clock()
            cur_ = self.topic
            if cur_ is not None and self.turns and now - self.turns[-1][2] > self.TOPIC_IDLE_S and c.kind != "resume":
                self.topics.remove(cur_)        # the old topic must not describe a new conversation
            self.last = c
            if c.text:
                self.turns.append(("user", c.text, now))
            if c.kind == "change_topic":
                cur = self.topic
                if cur:
                    cur.status = "suspended"
                    if self.interrupted or self.said:
                        cur.unfinished = cur.unfinished or " ".join(self.said)[-200:]
            elif c.kind == "resume":
                sus = [t for t in self.topics if t.status == "suspended"]
                if sus and not (self.topic and self.interrupted):
                    if self.topic:
                        self.topic.status = "suspended"
                    sus[-1].status = "active"
                    self.topics.remove(sus[-1])
                    self.topics.append(sus[-1])
            elif self.topic is None and c.text and len(c.text.split()) >= 3 and c.kind not in ("pause", "resume", "cancel"):
                self.topics.append(Topic(self._title(c.text), now))
            elif self.topic is not None and c.kind in ("side_question",) and self._unrelated(c.text):
                pass                                       # a quick side question stays inside the current topic
            if c.deferred and self.topic:
                self.topic.deferred.extend(c.deferred)
            if c.topic_change and c.text and self.topic is None:
                self.topics.append(Topic(self._title(c.text), now))
            t = self.topic
            if t and c.text:
                t.last_user = c.text
            self._learn(c)
            del self.topics[:-6]

    @staticmethod
    def _unrelated(text: str) -> bool:
        return False

    def _learn(self, c: Cleaned) -> None:
        text = c.text
        for rx, bucket in ((_DECISION, self.decisions), (_REJECT, self.rejected)):
            for m in rx.finditer(text):
                s = m.group(0).strip(" ,.")
                if s and s.lower() not in {x.lower() for x in bucket}:
                    bucket.append(s)
        for m in _PREF.finditer(text):
            key = re.sub(r"[^a-z ]", "", m.group(0).lower()).strip()
            if len(key) > 6:
                self.prefs[key] = self.prefs.get(key, 0) + 1
        if len(self.prefs) > 40:
            self.prefs.pop(next(iter(self.prefs)))

    # ---- the assistant's own side
    def reply_start(self) -> None:
        with self.lock:
            self.said, self.reply_active = [], True              # `interrupted` stays until the next reply completes: the new answer needs it

    def assistant_sentence(self, text: str) -> None:
        with self.lock:
            self.said.append(text)
            self.turns.append(("assistant", text, self.clock()))
            if self.topic:
                self.topic.last_assistant = text

    def reply_done(self) -> None:
        with self.lock:
            self.reply_active, self.interrupted = False, None
            if self.topic:
                self.topic.unfinished = ""

    def reply_interrupted(self) -> bool:
        """You cut in (or said stop) while a reply was being spoken. Remember where it was; True if something was cut off."""
        with self.lock:
            if not self.reply_active and not self.said:
                return False
            was = bool(self.said) and self.reply_active
            if was:
                self.interrupted = {"said": " ".join(self.said)[-240:], "last": self.said[-1], "t": self.clock()}
                if self.topic:
                    self.topic.unfinished = self.interrupted["last"]
            self.reply_active = False
            return was

    def device_changed(self) -> None:
        self.device_changed_at = self.clock()

    # ---- what Claude is told (compact; never the whole conversation)
    def note(self, text: str) -> str:
        with self.lock:
            now = self.clock()
            parts: List[str] = []
            c = self.last
            if self.topic:
                parts.append(f"topic: '{self.topic.title}'")
            sus = [t for t in self.topics if t.status == "suspended"]
            if sus:
                parts.append("set aside (return only if asked): " + "; ".join(
                    f"'{t.title}'" + (f" (you were saying: {t.unfinished[:90]})" if t.unfinished else "") for t in sus[-2:]))
            if self.interrupted and now - self.interrupted["t"] < 120:
                parts.append(f"you were interrupted mid-answer while saying: '{self.interrupted['last'][:140]}'. A short follow-up like "
                             "'where exactly?' is about that. If asked to continue, resume from there without repeating what was said")
            if c is not None:
                if c.superseded:
                    parts.append("the user took back: '" + " / ".join(s[:60] for s in c.superseded[-2:]) + "'. Act only on their final wording")
                if c.deferred:
                    parts.append("the user abandoned or postponed: '" + " / ".join(c.deferred[-2:]) + "' (remember it; do not do it unless asked)")
                if c.complaint:
                    parts.append("the user is repeating something they already told you: acknowledge briefly and use it")
                if c.emphasis:
                    parts.append("they stressed that: treat it as important")
                if c.kind == "clarify" and self.turns:
                    parts.append("a short clarifying question: answer it about your last statement")
            rep = [k for k, n in self.prefs.items() if n >= 2]
            if rep:
                parts.append("preferences they have now stated more than once (acknowledge; never ask again): " + "; ".join(rep[-2:]))
            if self.decisions:
                parts.append("decided so far: " + "; ".join(list(self.decisions)[-3:]))
            if self.rejected:
                parts.append("ruled out: " + "; ".join(list(self.rejected)[-2:]))
            ref = self._reference(text)
            if ref:
                parts.append(f"'that/it' most likely means: {ref}")
            env = self.env() or {}
            if env and now - self.device_changed_at < 120:
                parts.append("audio just changed (temporary, not a preference): " + ", ".join(f"{k} {v}" for k, v in env.items() if v))
            parts.append("local time " + time.strftime("%-I:%M %p", time.localtime(self.wall())))
            return "[Conversation note: " + ". ".join(parts) + "] "

    def _reference(self, text: str) -> str:
        words = text.split()
        if len(words) > 10 or not _REFERENCE.search(text):
            return ""
        for who, said, t in reversed(self.turns):
            if who == "assistant" and self.clock() - t < 180:
                return f"your last statement, '{said[:120]}'"
        for who, said, t in list(self.turns)[-3:-1][::-1]:
            if who == "user":
                return f"what they said before, '{said[:120]}'"
        return ""

    def summary(self) -> Dict:
        with self.lock:
            return {"topic": self.topic.title if self.topic else None,
                    "suspended": [t.title for t in self.topics if t.status == "suspended"],
                    "decisions": list(self.decisions), "interrupted": bool(self.interrupted)}


# ---------------------------------------------------------------------------------------------- state machine
STATES = ("IDLE", "WAKE_WORD_DETECTED", "LISTENING", "SPEECH_IN_PROGRESS", "POSSIBLE_THINKING_PAUSE", "UTTERANCE_FINALISATION",
          "TRANSCRIPTION_STREAMING", "INTENT_RESOLUTION", "CLAUDE_PROCESSING", "RESPONSE_STREAMING", "TTS_GENERATION", "SPEAKING",
          "USER_INTERRUPTION", "CONTEXT_RECONCILIATION", "TASK_EXECUTION", "WAITING_FOR_USER", "AUDIO_RECOVERY", "SESSION_SUSPENDED")


class ConversationStateMachine:
    """Event-driven, never blocks. `interrupt()` is legal from every state and is the one move that always succeeds at once."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, on_change: Optional[Callable[[str, str], None]] = None):
        self.clock, self.on_change = clock, on_change
        self.state = "IDLE"
        self._before_recovery = "LISTENING"
        self.history: Deque[tuple] = deque(maxlen=60)
        self._lock = threading.Lock()

    def go(self, state: str, why: str = "") -> bool:
        assert state in STATES, state
        with self._lock:
            old = self.state
            if state == old:
                return False
            if old == "AUDIO_RECOVERY" and state not in ("AUDIO_RECOVERY", "IDLE", "SESSION_SUSPENDED"):
                self._before_recovery = state                 # remember where to go back to
                return False
            if state == "AUDIO_RECOVERY":
                self._before_recovery = old
            self.state = state
            self.history.append((self.clock(), old, state, why))
        if self.on_change:
            try:
                self.on_change(state, why)
            except Exception:
                pass
        return True

    def audio_restored(self) -> None:
        with self._lock:
            ok = self.state == "AUDIO_RECOVERY"
            back = self._before_recovery
        if ok:
            with self._lock:
                self.state = "IDLE" if back in ("AUDIO_RECOVERY",) else back
                self.history.append((self.clock(), "AUDIO_RECOVERY", self.state, "audio restored"))

    def interrupt(self, why: str = "user spoke") -> None:
        """SPEAKING (or any state) -> USER_INTERRUPTION -> CONTEXT_RECONCILIATION -> LISTENING, in one call."""
        self.go("USER_INTERRUPTION", why)
        self.go("CONTEXT_RECONCILIATION", "reconcile")
        self.go("LISTENING", "ready")

    def snapshot(self) -> Dict:
        with self._lock:
            return {"state": self.state, "recent": [(round(t, 2), a, b, w) for t, a, b, w in list(self.history)[-6:]]}


# ---------------------------------------------------------------------------------------------- speech-ready text
_FENCE = re.compile(r"```.*?```", re.S)
_URL = re.compile(r"https?://\S+|www\.\S+")
_PATH = re.compile(r"(?:/[\w.\-]+){3,}")


def speech_ready(text: str) -> str:
    """Markdown, URLs, code and symbols become something a person would actually say."""
    t = _FENCE.sub(" The code is on your screen. ", text)
    t = re.sub(r"`([^`]*)`", lambda m: m.group(1) if len(m.group(1)) <= 24 and " " not in m.group(1) else "that snippet", t)
    t = _URL.sub("a link", t)
    t = _PATH.sub("that path", t)
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", t, flags=re.M)
    t = re.sub(r"[*_~>|]{1,3}", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = t.replace("&", " and ").replace("→", " to ").replace("=>", " to ").replace("->", " to ")
    return " ".join(t.split())
