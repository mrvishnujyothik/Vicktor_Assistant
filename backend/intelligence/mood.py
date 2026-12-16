"""Vocal and wording cues -> a *tentative* mood hint. This is an estimate from a few measurable signals (loudness, pitch
movement, speaking rate, words used), never a diagnosis. Confidence is capped, "unclear" is the default, and what you say about
how you feel always wins over anything inferred."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

SR = 16000
MAX_CONFIDENCE = 0.6                       # never claim more than "possibly"
LABELS = ("calm", "excited", "frustrated", "tired", "urgent", "confused", "sad", "angry", "focused", "playful")

_TEXT: Dict[str, re.Pattern] = {
    "frustrated": re.compile(r"\b(again|still (?:not|doesn'?t|isn'?t)|not working|doesn'?t work|keeps? (?:failing|crashing)|why (?:is|isn'?t|won'?t|does)n?'?t?|ugh|annoying|useless|broken|i told you|already (?:said|told))\b"),
    "angry": re.compile(r"\b(shut up|stupid|idiot|hate (?:this|it)|damn|hell|worst|furious|so angry)\b"),
    "tired": re.compile(r"\b(tired|exhausted|sleepy|drained|no energy|can'?t focus|worn out|burnt? out)\b"),
    "sad": re.compile(r"\b(sad|down today|depressed|lonely|miserable|feel(?:ing)? low|upset)\b"),
    "confused": re.compile(r"\b(confused|don'?t understand|doesn'?t make sense|what do you mean|lost me|not sure what|how does that)\b"),
    "urgent": re.compile(r"\b(urgent|asap|right now|immediately|hurry|quick(?:ly)?|emergency|deadline|in a rush)\b"),
    "excited": re.compile(r"\b(awesome|amazing|let'?s go|can'?t wait|so excited|fantastic|love (?:it|this)|yes!)\b"),
    "playful": re.compile(r"\b(haha|lol|just kidding|joke|funny|fun)\b"),
}
_STATED = [(re.compile(r"\bi(?:'m| am)(?: really| so| very)? not (?:tired|sad|angry|upset|frustrated)\b"), "calm"),
           (re.compile(r"\bi(?:'m| am| feel)(?: really| so| very)? (?:tired|exhausted)\b"), "tired"),
           (re.compile(r"\bi(?:'m| am| feel)(?: really| so| very)? (?:frustrated|annoyed)\b"), "frustrated"),
           (re.compile(r"\bi(?:'m| am| feel)(?: really| so| very)? (?:sad|down|low)\b"), "sad"),
           (re.compile(r"\bi(?:'m| am| feel)(?: really| so| very)? (?:excited|happy|great)\b"), "excited"),
           (re.compile(r"\bi(?:'m| am| feel)(?: really| so| very)? (?:confused|lost)\b"), "confused"),
           (re.compile(r"\bi(?:'m| am| feel)(?: really| so| very)? (?:focused|busy)\b"), "focused")]

ADVICE = {
    "frustrated": "Stay calm; give concise, concrete troubleshooting.",
    "angry": "Do not escalate; acknowledge briefly and clarify the problem.",
    "tired": "Keep replies short and suggest lighter tasks, without assuming they are actually tired.",
    "sad": "Be gentle and supportive; keep it short.",
    "confused": "Slow down and explain step by step in simple terms.",
    "urgent": "Prioritise the immediate action; skip preamble.",
    "excited": "Match their energy a little; stay engaging.",
    "focused": "Minimise chatter; just the answer.",
    "playful": "A lighter, relaxed tone is fine.",
}


@dataclass
class Mood:
    label: str = "unclear"
    confidence: float = 0.0
    stated: bool = False              # the owner said it themselves (then it is not an estimate)
    cues: str = ""

    def hint(self) -> str:
        """Text for the model, or '' when there is nothing worth saying."""
        if self.label in ("unclear", "calm") or (not self.stated and self.confidence < 0.3):
            return ""
        how = "The owner said" if self.stated else "Voice/wording cues weakly suggest (an estimate, not a fact)"
        return f"[{how}: {self.label}. {ADVICE.get(self.label, '')}] "


def audio_features(audio: np.ndarray, words: int) -> Dict[str, float]:
    audio = np.asarray(audio, dtype=np.float32)
    secs = max(len(audio) / SR, 0.1)
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    # pitch track by autocorrelation on 40 ms frames (75-400 Hz); its variation is a coarse "expressiveness" cue
    f0 = []
    n = int(0.04 * SR)
    for i in range(0, max(len(audio) - n, 1), n):
        fr = audio[i:i + n]
        if fr.size < n or np.sqrt(np.mean(fr ** 2)) < 0.01:
            continue
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, "full")[n - 1:]
        lo, hi = int(SR / 400), int(SR / 75)
        if ac[0] <= 0 or hi >= len(ac):
            continue
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] / ac[0] > 0.3:
            f0.append(SR / k)
    return {"rms": rms, "wps": words / secs, "secs": secs,
            "pitch_cv": float(np.std(f0) / np.mean(f0)) if len(f0) > 4 else 0.0}


def estimate(text: str, audio: Optional[np.ndarray] = None, baseline: Optional[Dict[str, float]] = None,
             feats: Optional[Dict[str, float]] = None) -> Mood:
    t = " ".join(text.lower().split())
    for rx, label in _STATED:
        if rx.search(t):
            return Mood(label, 1.0, True, "said so")
    score: Dict[str, float] = {}
    cues = []
    for label, rx in _TEXT.items():
        if rx.search(t):
            score[label] = score.get(label, 0) + 0.35
            cues.append(f"words:{label}")
    if t.count("!") >= 2:
        score["excited"] = score.get("excited", 0) + 0.15
    if feats is None and audio is not None and len(audio) > SR * 0.8:
        feats = audio_features(audio, len(t.split()))
    if feats is not None and feats.get("secs", 0) > 0.8:
        f = feats
        b = baseline or {"rms": 0.06, "wps": 2.6, "pitch_cv": 0.18}
        loud, fast, slow, flat = f["rms"] > 1.6 * b["rms"], f["wps"] > 1.4 * b["wps"], f["wps"] < 0.6 * b["wps"], f["pitch_cv"] < 0.5 * b["pitch_cv"]
        if loud and fast:
            score["urgent"] = score.get("urgent", 0) + 0.2
            score["angry"] = score.get("angry", 0) + 0.1
            cues.append("voice:loud+fast")
        if slow and flat:
            score["tired"] = score.get("tired", 0) + 0.25
            cues.append("voice:slow+flat")
        if f["pitch_cv"] > 1.6 * b["pitch_cv"] and fast:
            score["excited"] = score.get("excited", 0) + 0.2
            cues.append("voice:lively")
        if f["wps"] > 1.2 * b["wps"] and not loud and flat:
            score["focused"] = score.get("focused", 0) + 0.15
    if not score:
        return Mood("unclear", 0.0, False, "")
    label = max(score, key=score.get)
    return Mood(label, round(min(MAX_CONFIDENCE, score[label]), 2), False, ",".join(cues))
