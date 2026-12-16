"""Live loop: EMEET mic -> VAD segmenter -> Whisper -> wake-word match."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .noise_filter import too_quiet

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
    speaker: Optional[str] = None      # verified profile name
    speaker_score: float = 0.0
    speaker_status: str = "unchecked"  # verified | uncertain | unknown | too_short | unchecked
    typed: bool = False                # typed in the dashboard, not spoken
    persona: Optional[str] = None      # which wake name was used (match fn may return a 3rd item)
    stt_conf: float = 1.0              # how sure the recogniser was of the words (typed text is always 1.0)
    feats: Optional[dict] = None       # loudness / pitch movement / speaking rate of this utterance (for the mood hint)


class Listener:
    def __init__(self, am: AudioManager, stt, vad, on_heard: Callable[[Heard], None],
                 match: Callable, muted: Optional[Callable[[], bool]] = None,
                 on_speech_start: Optional[Callable[[], None]] = None,
                 verify: Optional[Callable] = None, seg_kwargs: Optional[dict] = None,
                 on_level: Optional[Callable[[float], None]] = None, min_dbfs: float = -52.0):
        self.am, self.stt, self.on_heard, self.match = am, stt, on_heard, match
        self.seg = Segmenter(vad, **(seg_kwargs or {}))
        self.verify = verify
        self.on_level = on_level
        self.min_dbfs = min_dbfs
        self.on_speech_start = on_speech_start or (lambda: None)
        self.muted = muted or (lambda: False)  # lets later phases mute while TTS plays
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)
        self._stop = False

    def process_audio(self, audio: np.ndarray) -> None:
        """Run an utterance through STT + wake matching (also used by tests)."""
        t0 = time.time()
        if too_quiet(audio, self.min_dbfs):
            return  # far-away murmur / room tone: not worth transcribing
        tr = self.stt.transcribe(audio)
        if not tr.text.strip(" ."):
            return  # VAD false-trigger on noise: nothing was said
        m = self.match(tr.text)
        h = Heard(tr.text, m is not None, m[0] if m else "", m[1] if m else 0.0,
                  tr.seconds, time.time() - t0, persona=m[2] if m and len(m) > 2 else None,
                  stt_conf=getattr(tr, "confidence", 1.0))
        try:
            from backend.intelligence.mood import audio_features
            h.feats = audio_features(audio, len(tr.text.split()))
        except Exception:
            h.feats = None
        if self.verify is not None:
            v = self.verify(audio)
            h.speaker, h.speaker_score, h.speaker_status = v.speaker, round(v.score, 2), v.status
        self.on_heard(h)

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        """Listen until stop(). Re-opens the stream on the new device if the Mac's audio
        devices change (Bluetooth connects, USB unplugged, default input switched) or it fails."""
        changed = threading.Event()
        self.am.watch(lambda names: changed.set())
        self.am.on_selection(changed.set)                  # picking another device on the dashboard re-opens the mic at once
        told_none = False
        try:
            while not self._stop:
                changed.clear()
                self.am.refresh()
                dev = self.am.input_device()
                if dev is None:
                    self.am.note_active("input", None)
                    if not told_none:
                        told_none = True
                        print("No microphone available: not listening. Connect one, or pick another input.", flush=True)
                    changed.wait(3.0)
                    continue
                told_none = False
                print(f"Using microphone: {dev.name} [{dev.transport}]", flush=True)
                try:
                    self._stream_until(dev, changed)
                except Exception as e:  # device vanished mid-stream, Bluetooth still connecting, permission refused ...
                    print(f"Audio error ({type(e).__name__}: {e}); trying another input...", flush=True)
                    self.am.mark_bad("input", dev)
                    self.am.emit("error", side="input", name=dev.name, error=type(e).__name__)
                    self.am.note_active("input", None)
                    time.sleep(1.0)
        finally:
            self.am.stop_watch()

    def _stream_until(self, dev, changed: threading.Event) -> None:
        def cb(indata, frames, t, status):
            try:
                self._q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass  # drop rather than block the audio thread

        with self.am._sd.InputStream(device=dev.index, samplerate=SR, channels=1,
                                     blocksize=FRAME, dtype="float32", callback=cb):
            self.am.note_active("input", dev)               # only announced once the stream has really opened
            while not self._stop and not changed.is_set():
                try:
                    frame = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if self.on_level is not None:
                    self.on_level(float(np.sqrt(np.mean(frame ** 2))))
                if self.muted():
                    self.seg.reset()
                    continue
                was_active = self.seg.active
                utt = self.seg.feed(frame)
                if self.seg.active and not was_active:
                    self.on_speech_start()
                if utt is not None:
                    self.process_audio(utt)
        self.seg.reset()
