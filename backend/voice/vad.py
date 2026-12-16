"""Voice activity detection + utterance segmentation (16 kHz mono, 30 ms frames)."""
from __future__ import annotations

from collections import deque
from typing import Callable, List, Optional

import numpy as np

SR = 16000
FRAME = 480  # 30 ms


class SileroVAD:
    """Silero VAD (ONNX) via openwakeword's bundled copy. Returns speech prob for one frame."""

    def __init__(self):
        from openwakeword.vad import VAD
        try:
            self._v = VAD()
        except Exception as e:                       # fresh install: the Silero model file has not been downloaded yet
            if "NO_SUCHFILE" not in str(e) and "doesn't exist" not in str(e) and not isinstance(e, (FileNotFoundError, OSError)):
                raise
            from openwakeword import utils
            utils.download_models()                  # one-time download of openWakeWord's helper models (needs internet)
            self._v = VAD()

    def __call__(self, frame_f32: np.ndarray) -> float:
        pcm = (np.clip(frame_f32, -1, 1) * 32767).astype(np.int16)
        return float(self._v.predict(pcm, frame_size=FRAME))

    def reset(self) -> None:
        self._v.reset_states()


class EnergyVAD:
    """Fallback: adaptive noise-floor energy gate. Crude but dependency-free."""

    def __init__(self, margin_db: float = 12.0):
        self.floor = 1e-3
        self.margin = 10 ** (margin_db / 20)

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2))) + 1e-9
        speech = rms > self.floor * self.margin
        if not speech:  # track the floor only on non-speech
            self.floor = 0.95 * self.floor + 0.05 * rms
        return 1.0 if speech else 0.0

    def reset(self) -> None:
        pass


class Segmenter:
    """Feeds frames, emits complete utterances (float32 arrays) with pre-roll."""

    def __init__(self, vad: Callable[[np.ndarray], float], threshold: float = 0.5,
                 start_frames: int = 3, end_silence_ms: int = 700, preroll_ms: int = 450,
                 max_utterance_s: float = 15.0, min_utterance_ms: int = 250):
        self.vad, self.th = vad, threshold
        self.start_frames = start_frames
        self.end_frames = max(1, end_silence_ms // 30)
        self.preroll = deque(maxlen=max(1, preroll_ms // 30))
        self.max_frames = int(max_utterance_s * 1000 / 30)
        self.min_frames = max(1, min_utterance_ms // 30)
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.buf: List[np.ndarray] = []
        self.hits = 0
        self.silence = 0
        self.preroll.clear()

    def feed(self, frame: np.ndarray) -> Optional[np.ndarray]:
        is_speech = self.vad(frame) >= self.th
        if not self.active:
            self.preroll.append(frame)
            self.hits = self.hits + 1 if is_speech else 0
            if self.hits >= self.start_frames:
                self.active = True
                self.buf = list(self.preroll)
                self.silence = 0
            return None
        self.buf.append(frame)
        self.silence = 0 if is_speech else self.silence + 1
        if self.silence >= self.end_frames or len(self.buf) >= self.max_frames:
            speech_frames = len(self.buf) - self.silence
            out = np.concatenate(self.buf) if speech_frames >= self.min_frames else None
            self.reset()
            return out
        return None
