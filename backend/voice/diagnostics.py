"""Microphone level test, speaker tone test, and a full diagnostic report."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List

import numpy as np

from .audio_manager import AudioManager


def dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x.astype(np.float64))))) if x.size else 0.0
    return -120.0 if rms < 1e-6 else 20.0 * np.log10(rms)


def make_tone(freq: float, seconds: float, sr: int, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    y = amp * np.sin(2 * np.pi * freq * t)
    fade = int(0.01 * sr)  # avoid clicks
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)
    return y.astype(np.float32)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class Report:
    checks: List[Check] = field(default_factory=list)

    def add(self, name, ok, detail=""):
        self.checks.append(Check(name, bool(ok), detail))

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.checks)

    def render(self) -> str:
        lines = [f"[{'PASS' if c.ok else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks]
        lines.append("RESULT: " + ("ALL CHECKS PASSED" if self.passed else "SOME CHECKS FAILED"))
        return "\n".join(lines)


def record(am: AudioManager, seconds: float) -> np.ndarray:
    dev = am.input_device()
    sr = int(am.config.get("sample_rate", 16000))
    data = am._sd.rec(int(seconds * sr), samplerate=sr, channels=int(am.config.get("channels_in", 1)),
                      dtype="float32", device=dev.index)
    am._sd.wait()
    return data[:, 0]


def play(am: AudioManager, y: np.ndarray, sr: int) -> None:
    dev = am.output_device()
    am._sd.play(y, samplerate=sr, device=dev.index)
    am._sd.wait()


def run_diagnostics(am: AudioManager, mic_seconds: float = 2.0, play_tone: bool = True,
                    loopback: bool = True) -> Report:
    r = Report()
    r.add("EMEET detected", am.emeet_present(), am.config.get("preferred_device_name", ""))
    din, dout = am.input_device(), am.output_device()
    r.add("Input device", din is not None, f"{din.name} (#{din.index})" if din else "none")
    r.add("Output device", dout is not None, f"{dout.name} (#{dout.index})" if dout else "none")
    if not (din and dout):
        return r
    sr = int(am.config.get("sample_rate", 16000))
    try:
        am._sd.check_input_settings(device=din.index, samplerate=sr, channels=1)
        r.add("Input supports 16 kHz mono", True, "")
    except Exception as e:
        r.add("Input supports 16 kHz mono", False, str(e))
    try:
        am._sd.check_output_settings(device=dout.index, samplerate=sr, channels=1)
        r.add("Output supports 16 kHz mono", True, "")
    except Exception as e:
        r.add("Output supports 16 kHz mono", False, str(e))
    try:
        x = record(am, mic_seconds)
        level = dbfs(x)
        r.add("Mic capture", x.size > 0 and np.isfinite(level),
              f"{x.size} samples, level {level:.1f} dBFS" + (" (silent/muted?)" if level < -90 else ""))
    except Exception as e:
        r.add("Mic capture", False, str(e))
    if play_tone:
        try:
            play(am, make_tone(880, 0.4, sr), sr)
            r.add("Speaker playback", True, "880 Hz tone played")
        except Exception as e:
            r.add("Speaker playback", False, str(e))
    if play_tone and loopback:
        # Record while playing a tone: shows how much speaker bleeds into the mic,
        # which is exactly what echo cancellation must handle in later phases.
        try:
            tone = make_tone(1000, 1.0, sr, amp=0.3)
            rec = am._sd.playrec(tone, samplerate=sr, channels=1, dtype="float32",
                                 device=(din.index, dout.index))
            am._sd.wait()
            lvl = dbfs(rec[:, 0])
            r.add("Echo loopback measured", np.isfinite(lvl), f"mic level during playback {lvl:.1f} dBFS")
        except Exception as e:
            r.add("Echo loopback measured", False, str(e))
    return r
