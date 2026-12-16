"""Local transcription with faster-whisper (CTranslate2, int8 on CPU)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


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
        t0 = time.time()
        segs, info = self.model.transcribe(
            audio.astype(np.float32), language=self.language, beam_size=1,
            vad_filter=False, condition_on_previous_text=False,
            initial_prompt="Vicktor, open Claude Code. Doom, analyse this.")  # biases spelling of the wake word
        text = " ".join(s.text.strip() for s in segs).strip()
        return Transcript(text, info.language, time.time() - t0)
