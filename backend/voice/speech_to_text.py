"""Local transcription with faster-whisper (CTranslate2, int8 on CPU)."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from .ml_lock import ML_LOCK


VOCAB = ("Vicktor, Doom, Master Vishnu. Vicktor, open Safari. Doom, ask Claude to fix the failing tests. "
         "Set the volume to thirty. Take a screenshot. VAPT, API, GitHub, Claude Code.")


def normalize_peak(audio: np.ndarray, target: float = 0.6, max_gain: float = 8.0) -> np.ndarray:
    """Bring quiet / distant speech up to a healthy level for recognition (never boosts silence into noise)."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 0.01:
        return audio
    return (audio * min(max_gain, target / peak)).astype(np.float32)


@dataclass
class Transcript:
    text: str
    language: str
    seconds: float  # processing time
    confidence: float = 1.0   # 0-1, how sure the recogniser is (mean per-segment probability)
    second_opinion: bool = False   # the bigger model re-checked a doubtful clip


class WhisperSTT:
    """Fast model first; when it is unsure, a bigger model gets a second look. That keeps clear speech at ~0.3 s and
    spends the extra ~0.7 s only on the clips that would otherwise be misunderstood (noisy, distant, accented)."""

    multilingual, multi, multi_name = False, None, "small"     # class defaults: Kannada+English model is optional

    def __init__(self, model: str = "base.en", language: str = "en", second: str = "small.en", retry_below: float = 0.72):
        from faster_whisper import WhisperModel
        self.language, self.retry_below, self.second_name = language, retry_below, second
        self.model = WhisperModel(model, device="cpu", compute_type="int8")
        self.big = None
        self.multi, self.multi_name, self.multilingual = None, "small", False   # Kannada+English: a multilingual model, loaded on demand
        if second and second != model:
            threading.Thread(target=self._load_big, args=(second,), daemon=True, name="stt-second").start()

    def _load_big(self, name: str) -> None:
        try:
            from faster_whisper import WhisperModel
            m = WhisperModel(name, device="cpu", compute_type="int8")
            with ML_LOCK:
                self.big = m
        except Exception:
            self.big = None                                   # offline / no download: the fast model alone is fine

    def set_multilingual(self, on: bool) -> None:
        """Kannada mode: use a multilingual model with automatic language choice, so Kannada, English and mixed speech work."""
        self.multilingual = bool(on)
        if on and self.multi is None:
            threading.Thread(target=self._load_multi, daemon=True, name="stt-multi").start()

    def _load_multi(self) -> None:
        try:
            from faster_whisper import WhisperModel
            m = WhisperModel(self.multi_name, device="cpu", compute_type="int8")
            with ML_LOCK:
                self.multi = m
        except Exception:
            self.multi = None

    def transcribe(self, audio: np.ndarray) -> Transcript:
        with ML_LOCK:
            t0 = time.time()
            audio = normalize_peak(audio.astype(np.float32))
            if self.multilingual and self.multi is not None:
                tr = self._run(self.multi, audio, auto=True)
                tr.seconds = time.time() - t0
                return tr
            tr = self._run(self.model, audio)
            if tr.text.strip(" .") and tr.confidence < self.retry_below and self.big is not None and len(audio) / 16000 < 30:
                tr2 = self._run(self.big, audio)
                if tr2.text.strip(" .") and tr2.confidence >= tr.confidence - 0.02:
                    tr = Transcript(tr2.text, tr2.language, 0.0, tr2.confidence, True)
            tr.seconds = time.time() - t0
            return tr

    def _run(self, model, audio: np.ndarray, auto: bool = False) -> Transcript:
        t0 = time.time()
        segs, info = model.transcribe(
            audio, language=None if auto else self.language, beam_size=3, vad_filter=False, condition_on_previous_text=False,
            initial_prompt=None if auto else VOCAB)  # biases spelling of names and commands
        # Whisper reports how likely a segment is non-speech / how unsure it is: drop the ones it doubts
        kept = [x for x in segs if not (x.no_speech_prob > 0.6 and x.avg_logprob < -0.7) and x.avg_logprob > -1.5]
        text = " ".join(x.text.strip() for x in kept).strip()
        conf = (sum(math.exp(x.avg_logprob) for x in kept) / len(kept)) if kept else 0.0
        return Transcript(text, info.language, time.time() - t0, round(conf, 3))
