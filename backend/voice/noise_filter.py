"""Keep room noise and speech-to-text inventions out of the transcript.

Whisper-style models "hear" stock phrases ("Thank you.", "See you in the next video") in silence and noise, and
loop on a phrase when fed a TV or music. None of that was said to Vicktor, so it is dropped before it reaches him
or the console."""
from __future__ import annotations

import re
import time
from collections import deque
from typing import Deque, Tuple

import numpy as np

_STOCK = {
    "thank you", "thanks", "thank you very much", "thanks for watching", "thank you for watching",
    "see you in the next video", "we'll see you in the next video", "see you next time", "see you later",
    "bye", "bye bye", "goodbye", "you", "the end", "subscribe", "please subscribe", "like and subscribe",
    "i'll see you in the next one", "okay", "ok", "uh", "um", "hmm", "mm", "oh",
}
_PREFIX = ("subtitles by", "subtitled by", "transcribed by", "amara.org", "thanks for watching", "www.", "♪")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", text.lower())).strip()


def is_hallucination(text: str) -> bool:
    n = _norm(text)
    return not n or n in _STOCK or n.startswith(_PREFIX)


def internally_repeated(text: str, times: int = 3) -> bool:
    """'We have a lot of work to do. We have a lot of work to do. We have ...' (a loop, not speech)."""
    parts = [_norm(p) for p in re.split(r"[.!?]+", text) if _norm(p)]
    if len(parts) < times:
        return False
    return max(parts.count(p) for p in set(parts)) >= times


def too_quiet(audio: np.ndarray, min_dbfs: float = -52.0) -> bool:
    if audio.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))
    return 20 * np.log10(max(rms, 1e-9)) < min_dbfs


class RepeatGate:
    """Drops a line that keeps coming back (TV, a music loop): the 3rd identical line within `window_s`."""

    def __init__(self, window_s: float = 90.0, limit: int = 2, clock=time.time):
        self.window_s, self.limit, self.clock = window_s, limit, clock
        self._seen: Deque[Tuple[float, str]] = deque()

    def repeated(self, text: str) -> bool:
        now, n = self.clock(), _norm(text)
        while self._seen and now - self._seen[0][0] > self.window_s:
            self._seen.popleft()
        count = sum(1 for _, t in self._seen if t == n)
        self._seen.append((now, n))
        return count >= self.limit
