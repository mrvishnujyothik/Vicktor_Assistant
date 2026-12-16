"""Offline TTS via macOS `say`, played on the selected output device (interruptible)."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
import wave
from typing import Iterator, Optional

import numpy as np

from .audio_manager import AudioManager


def _default_synth(text, voice, rate, sr, effect=None, pitch=1.0, pbas=None):
    if effect or pitch != 1.0 or pbas is not None:
        from .voice_effects import synth_with_effect
        return synth_with_effect(text, voice, rate, sr, effect, pitch, pbas)
    return synth(text, voice, rate, sr)

_SENT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list:
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]


def synth(text: str, voice: Optional[str] = None, rate: int = 185, sr: int = 22050) -> np.ndarray:
    """Render text to float32 mono samples with macOS `say`."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = ["say", "-o", path, f"--data-format=LEI16@{sr}", "-r", str(rate)]
        if voice:
            cmd += ["-v", voice]
        subprocess.run(cmd + ["--", text], check=True, capture_output=True, timeout=60)
        with wave.open(path) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        return pcm.astype(np.float32) / 32768
    finally:
        os.unlink(path)


class Speaker:
    """Speaks sentence by sentence (first audio starts after one short sentence is rendered)."""

    def __init__(self, am: AudioManager, synth_fn=_default_synth, sr: int = 44100):
        self.am, self.synth, self.sr = am, synth_fn, sr
        self._stop = threading.Event()
        self._speaking = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.persona = None  # a Persona overrides the voice settings in the config

    def set_persona(self, persona) -> None:
        self.persona = persona

    def _voice(self):
        c, p = self.am.config, self.persona
        voice = p.voice if p else c.get("tts_voice")
        rate = p.rate if p else int(c.get("tts_rate_wpm", 185))
        return voice, rate

    def _fx(self) -> dict:
        c, p = self.am.config, self.persona
        effect = p.effect if p else c.get("tts_effect")
        pitch = p.pitch if p else float(c.get("tts_pitch", 1.0))
        pbas = p.pbas if p else None
        out = {"effect": effect, "pitch": pitch}
        if pbas is not None:
            out["pbas"] = pbas
        return out if (effect or pitch != 1.0 or pbas is not None) else {}

    @property
    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def say(self, text: str, block: bool = False) -> None:
        self.stop()
        self._stop.clear()
        self._speaking.set()
        self._thread = threading.Thread(target=self._run, args=(text,), daemon=True, name="tts")
        self._thread.start()
        if block:
            self._thread.join()

    def _run(self, text: str) -> None:
        try:
            cfg = self.am.config
            for sent in split_sentences(text):
                if self._stop.is_set():
                    break
                voice, rate = self._voice()
                audio = self.synth(sent, voice, rate, self.sr, **self._fx())
                if self._stop.is_set():
                    break
                dev = self.am.output_device()
                if dev is None:
                    break
                self.am._sd.play(audio, samplerate=self.sr, device=dev.index)
                end = len(audio) / self.sr
                waited = 0.0
                while waited < end + 0.05 and not self._stop.is_set():
                    self._stop.wait(0.03)
                    waited += 0.03
                if self._stop.is_set():
                    self.am._sd.stop()
        except Exception as e:
            print(f"TTS error: {e}", flush=True)
        finally:
            self._speaking.clear()

    def stop(self) -> None:
        """Interrupt speech immediately."""
        self._stop.set()
        try:
            self.am._sd.stop()
        except Exception:
            pass
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
