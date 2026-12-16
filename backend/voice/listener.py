"""Live loop: EMEET mic -> VAD segmenter -> Whisper -> wake-word match."""
from __future__ import annotations

import queue
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .audio_manager import AudioManager
from .vad import FRAME, SR, Segmenter


@dataclass
class Heard:
    text: str
    woke: bool
    command: str
    score: float
    stt_seconds: float
    latency_after_speech: float  # end-of-speech detected -> transcript ready


class Listener:
    def __init__(self, am: AudioManager, stt, vad, on_heard: Callable[[Heard], None],
                 match: Callable, muted: Optional[Callable[[], bool]] = None):
        self.am, self.stt, self.on_heard, self.match = am, stt, on_heard, match
        self.seg = Segmenter(vad)
        self.muted = muted or (lambda: False)  # lets later phases mute while TTS plays
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)
        self._stop = False

    def process_audio(self, audio: np.ndarray) -> None:
        """Run an utterance through STT + wake matching (also used by tests)."""
        t0 = time.time()
        tr = self.stt.transcribe(audio)
        if not tr.text.strip(" ."):
            return  # VAD false-trigger on noise: nothing was said
        m = self.match(tr.text)
        self.on_heard(Heard(tr.text, m is not None, m[0] if m else "", m[1] if m else 0.0,
                            tr.seconds, time.time() - t0))

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        dev = self.am.input_device()
        if dev is None:
            raise RuntimeError("no input device")

        def cb(indata, frames, t, status):
            try:
                self._q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass  # drop rather than block the audio thread

        with self.am._sd.InputStream(device=dev.index, samplerate=SR, channels=1,
                                     blocksize=FRAME, dtype="float32", callback=cb):
            while not self._stop:
                try:
                    frame = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if self.muted():
                    self.seg.reset()
                    continue
                utt = self.seg.feed(frame)
                if utt is not None:
                    self.process_audio(utt)
