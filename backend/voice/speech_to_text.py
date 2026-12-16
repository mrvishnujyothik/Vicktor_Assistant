"""Local transcription with faster-whisper (CTranslate2, int8 on CPU)."""
from __future__ import annotations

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


class WhisperSTT:
    def __init__(self, model: str = "base.en", language: str = "en"):
        from faster_whisper import WhisperModel
        self.language = language
        self.model = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray) -> Transcript:
        with ML_LOCK:
            return self._transcribe(audio)

    def _transcribe(self, audio: np.ndarray) -> Transcript:
        t0 = time.time()
        segs, info = self.model.transcribe(
            normalize_peak(audio.astype(np.float32)), language=self.language, beam_size=3,
            vad_filter=False, condition_on_previous_text=False,
            initial_prompt=VOCAB)  # biases spelling of names and commands
        # Whisper reports how likely a segment is non-speech / how unsure it is: drop the ones it doubts
        kept = [x for x in segs if not (x.no_speech_prob > 0.6 and x.avg_logprob < -0.7) and x.avg_logprob > -1.5]
        text = " ".join(x.text.strip() for x in kept).strip()
        return Transcript(text, info.language, time.time() - t0)
