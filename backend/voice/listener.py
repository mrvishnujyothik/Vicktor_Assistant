"""Live loop: EMEET mic -> VAD segmenter -> Whisper -> wake-word match."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .noise_filter import too_quiet
from .speech_to_text import audio_stats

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
    utt_id: str = ""                   # every spoken turn has its own id; typed ones are "t<n>"
    audio: Optional[dict] = None       # what the mic delivered: seconds, rms_dbfs, peak, clipped
    quality: str = "ok"                # ok | low | rejected  (from the transcription check)
    reasons: tuple = ()                # why parts of the clip were thrown away
    models_agree: Optional[bool] = None
    t_end: float = 0.0                 # wall-clock time the speech ended (utterance timeline)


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
        self._utt = 0                               # utterance counter: every turn gets one id, and nothing from an older turn can join it
        self.dropped_frames = 0                     # audio frames lost because transcription fell behind (should stay 0)
        self.on_utterance: Optional[Callable[[dict], None]] = None   # diagnostics: one dict per utterance, accepted or rejected
        self.stats = {"heard": 0, "rejected": 0, "low": 0}

    def process_audio(self, audio: np.ndarray) -> None:
        """Run an utterance through STT + wake matching (also used by tests)."""
        t0 = time.time()
        self._utt += 1
        uid = f"u{self._utt}"
        t_end = time.time()
        stats = audio_stats(audio)
        info = {"id": uid, "audio": stats, "t_end": t_end}
        if too_quiet(audio, self.min_dbfs):
            self._report({**info, "outcome": "ignored", "reason": f"too quiet ({stats['rms_dbfs']} dBFS)"})
            return  # far-away murmur / room tone: not worth transcribing
        tr = self.stt.transcribe(audio)
        quality = getattr(tr, "quality", "ok")
        info.update(stt_seconds=round(tr.seconds, 2), confidence=getattr(tr, "confidence", 1.0), quality=quality,
                    reasons=list(getattr(tr, "reasons", ())), models_agree=getattr(tr, "models_agree", None),
                    language=getattr(tr, "language", ""), no_speech=getattr(tr, "no_speech", 0.0))
        if quality == "rejected" or not tr.text.strip(" ."):
            self.stats["rejected"] += 1
            self._report({**info, "outcome": "rejected", "reason": "; ".join(info["reasons"]) or "no speech in the audio", "text": ""})
            return  # VAD false-trigger on noise: nothing was said, so nothing is invented
        m = self.match(tr.text)
        h = Heard(tr.text, m is not None, m[0] if m else "", m[1] if m else 0.0,
                  tr.seconds, time.time() - t0, persona=m[2] if m and len(m) > 2 else None,
                  stt_conf=getattr(tr, "confidence", 1.0), utt_id=uid, audio=stats, quality=quality,
                  reasons=tuple(info["reasons"]), models_agree=info["models_agree"], t_end=t_end)
        self.stats["heard"] += 1
        if quality == "low":
            self.stats["low"] += 1
            h.stt_conf = min(h.stt_conf, 0.3)                  # two models disagreed and neither is sure: he asks, he does not guess
        try:
            from backend.intelligence.mood import audio_features
            h.feats = audio_features(audio, len(tr.text.split()))
        except Exception:
            h.feats = None
        if self.verify is not None:
            v = self.verify(audio)
            h.speaker, h.speaker_score, h.speaker_status = v.speaker, round(v.score, 2), v.status
        self._report({**info, "outcome": "heard", "text": tr.text, "latency_s": round(time.time() - t0, 2),
                      "speaker": h.speaker, "speaker_score": h.speaker_score})
        self.on_heard(h)

    def _report(self, info: dict) -> None:
        if self.on_utterance is not None:
            try:
                self.on_utterance({**info, "dropped_frames": self.dropped_frames, "stats": dict(self.stats)})
            except Exception:
                pass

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
                self.dropped_frames += 1       # drop rather than block the audio thread, but count it so it is visible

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
