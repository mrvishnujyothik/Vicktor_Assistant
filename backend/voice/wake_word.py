"""Wake-word matching on transcripts. 'Vicktor' is a custom word with no pretrained
acoustic model, so we gate on VAD, transcribe, then fuzzy-match the first words."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Optional, Tuple

WAKE = "vicktor"
ALIASES = {"victor", "viktor", "vicktor", "vector", "victory", "vic tor", "pictor", "hector"}
_PUNCT = re.compile(r"[^\w\s]")


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def match_wake_word(text: str, threshold: float = 0.75) -> Optional[Tuple[str, float]]:
    """If the utterance starts with the wake word (optionally after 'hey/ok'),
    return (command_remainder, score); else None."""
    words = _PUNCT.sub(" ", text.lower()).split()
    if not words:
        return None
    start = 1 if words[0] in {"hey", "hi", "ok", "okay", "hello"} and len(words) > 1 else 0
    for n in (1, 2):  # allow "vic tor"
        cand = "".join(words[start:start + n])
        if not cand:
            continue
        score = 1.0 if cand in ALIASES else _sim(cand, WAKE)
        if score >= threshold:
            return " ".join(words[start + n:]), round(score, 2)
    return None


# --- multi-persona wake words -------------------------------------------------
_TITLES = {"doctor", "dr"}
_NAMES = {
    "vicktor": (ALIASES, 0.75),
    "doom": ({"doom", "doon", "doomed", "dune", "dome", "doom's", "doomm"}, 0.85),   # short word -> stricter fuzzy match
}


def match_persona(text: str):
    """Return (command_remainder, score, persona_key) if the utterance starts with a persona's name
    ('Vicktor', 'Doom', 'Doctor Doom'), optionally after 'hey/ok'; else None."""
    words = _PUNCT.sub(" ", text.lower()).split()
    if not words:
        return None
    start = 1 if words[0] in {"hey", "hi", "ok", "okay", "hello"} and len(words) > 1 else 0
    if len(words) > start + 1 and words[start] in _TITLES:
        start += 1
    for key, (aliases, th) in _NAMES.items():
        for n in (1, 2):
            cand = "".join(words[start:start + n])
            if not cand:
                continue
            score = 1.0 if cand in aliases else _sim(cand, key)
            if score >= th:
                return " ".join(words[start + n:]), round(score, 2), key
    return None
