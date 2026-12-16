"""The 15 voice modes. A mode changes how the same Claude brain behaves and is presented; it never creates a second
reasoning engine. Style tweaks ("be more concise", "speak slowly") layer on top of whichever mode is active."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class Mode:
    key: str
    label: str
    prompt: str
    rate: float = 1.0               # multiplies the speaking rate
    listen_only: bool = False       # transcribe, do not answer
    quiet_notifications: bool = False
    confirm_actions: bool = False   # every action needs a spoken yes
    language: Optional[str] = None  # 'kn' -> answer in Kannada
    aliases: Tuple[str, ...] = ()


MODES: Dict[str, Mode] = {m.key: m for m in [
    Mode("normal", "Normal", "Natural, friendly, everyday conversation.", aliases=("default", "regular")),
    Mode("professional", "Professional", "Formal, precise and businesslike. No jokes or slang.", 0.97, aliases=("work",)),
    Mode("developer", "Developer", "Engineering focus: be exact, name files, commands and trade-offs; prefer concrete steps over theory.", 1.05, aliases=("dev", "coding", "code")),
    Mode("learning", "Learning", "Teach step by step. Check understanding, give one small exercise, explain why not only what.", 0.95, aliases=("study", "teaching", "tutor")),
    Mode("creative", "Creative", "Imaginative and playful with ideas for films, music and stories. Offer options and vivid detail.", aliases=("film", "filmmaking", "writing")),
    Mode("companion", "Companion", "Warm, gentle and supportive; listen first, keep advice light.", 0.95, aliases=("support", "friendly")),
    Mode("fast", "Fast", "Answer in one or two short sentences. No preamble.", 1.12, aliases=("quick", "brief")),
    Mode("deep", "Deep Thinking", "Reason carefully and thoroughly: consider alternatives, state assumptions and trade-offs, then give a clear conclusion.", 1.0, aliases=("deep thinking", "thinking", "analysis", "think deeply")),
    Mode("quiet", "Quiet", "Say as little as possible; one short sentence unless asked for more.", 0.92, quiet_notifications=True, aliases=("silent mode", "low volume")),
    Mode("secure", "Secure", "Security first: be cautious, never assume permission, and state clearly what an action will do before it happens.", 0.97, confirm_actions=True, aliases=("safe", "strict", "security")),
    Mode("kannada", "Kannada", "The owner speaks Kannada, English or a mix. The speech recogniser writes Kannada phonetically in English letters (for example 'ivattu en madbeku' or 'Namaskara, hegiddira'): read it as Kannada and work out the meaning. Reply in Kannada script (ಕನ್ನಡ), keeping common English technical words as they are. Keep sentences short and plain.", 0.95, language="kn", aliases=("kannada mode",)),
    Mode("listening", "Listening", "", 1.0, listen_only=True, aliases=("listen", "transcribe", "transcription")),
    Mode("task", "Task", "Task-oriented: confirm the goal, break it into steps, act, and report results tersely.", 1.05, aliases=("tasks", "execution")),
    Mode("research", "Research", "Research assistant: compare sources and options, separate facts from opinion, say how sure you are.", 1.0, aliases=("researching",)),
    Mode("dnd", "Do Not Disturb", "Be extremely brief and never volunteer anything.", 0.95, quiet_notifications=True, aliases=("do not disturb", "don't disturb", "dont disturb", "busy")),
]}

_BY_NAME = {n: m.key for m in MODES.values() for n in (m.key, m.label.lower(), *m.aliases)}
_NAMES = "|".join(sorted((re.escape(n) for n in _BY_NAME), key=len, reverse=True))
_SET = re.compile(r"^(?:please |now |ok |okay )*(?:(?:switch|change|go|set(?: yourself)?|put (?:yourself )?)(?: (?:over|back))? to|activate|enable|turn on|start|enter|use|"
                  r"return to|back to|go back to) (?:the )?(" + _NAMES + r")(?: mode)?\b", re.I)
_KANNADA = re.compile(r"^(?:please )?(?:speak|talk|reply|respond|answer)(?: to me)?(?: in)? kannada\b|^(?:switch|change) to kannada\b", re.I)
_NORMAL = re.compile(r"^(?:please )?(?:talk|speak|go back|return|be)(?: to me)? normal(?:ly)?\b|^back to normal\b|^(?:speak|talk|reply|respond) (?:in )?english\b", re.I)


@dataclass
class Style:
    length: str = ""     # "concise" | "detailed"
    pace: str = ""       # "slow" | "fast"
    mood_aware: bool = True


_STYLE = [
    (re.compile(r"\b(be more concise|be brief|keep it short|shorter answers|don'?t give (?:me )?lengthy|less detail|short answers)\b"), ("length", "concise")),
    (re.compile(r"\b(explain in detail|more detail|go into detail|be more detailed|longer answers|elaborate)\b"), ("length", "detailed")),
    (re.compile(r"\b(speak slowly|talk slowly|slow down|more slowly)\b"), ("pace", "slow")),
    (re.compile(r"\b(speak faster|talk faster|speed up|more quickly)\b"), ("pace", "fast")),
    (re.compile(r"\b(speak|talk) normally\b|\bnormal speed\b|\breset (?:your )?style\b"), ("reset", "")),
    (re.compile(r"\bstop (?:analy[sz]ing|reading|guessing) (?:my )?(?:mood|feelings?|emotions?)\b|\bdon'?t (?:analy[sz]e|guess) (?:my )?mood\b"), ("mood", "off")),
    (re.compile(r"\b(?:start|resume) (?:analy[sz]ing|reading) (?:my )?mood\b|\bmood (?:analysis )?on\b"), ("mood", "on")),
]


_BARE = re.compile(r"^(?:please )?(" + _NAMES + r") mode(?: please)?$", re.I)


def parse_mode(text: str) -> Optional[str]:
    """'switch to developer mode' -> 'developer'; 'speak Kannada' -> 'kannada'; 'talk normally' -> 'normal'."""
    t = " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())
    m = _SET.match(t)
    if m:
        return _BY_NAME[m.group(1).lower()]
    m = _BARE.match(t)
    if m:
        return _BY_NAME[m.group(1).lower()]
    if _KANNADA.match(t):
        return "kannada"
    return None


def parse_style(text: str) -> Optional[Tuple[str, str]]:
    t = " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())
    if _NORMAL.match(t) and "english" not in t:
        return ("reset", "")
    for rx, change in _STYLE:
        if rx.search(t) and len(t.split()) <= 9:        # a short instruction, not a sentence that happens to contain the words
            return change
    return None


def mode_prompt(mode: Mode, style: Style) -> str:
    parts = []
    if mode.prompt:
        parts.append(f" Current voice mode: {mode.label}. {mode.prompt}")
    if style.length == "concise":
        parts.append(" The owner asked for concise answers: keep replies to one or two short sentences.")
    elif style.length == "detailed":
        parts.append(" The owner asked for detailed explanations: give full reasoning and examples (still plain spoken sentences).")
    return "".join(parts)


def speech_rate(base: float, mode: Mode, style: Style) -> float:
    r = base * mode.rate
    if style.pace == "slow":
        r *= 0.82
    elif style.pace == "fast":
        r *= 1.2
    return r
