"""Voice personas: pitch/tempo + 'armoured mask' resonance, built on macOS `say` output.
A stylised villain voice for fun — it does not clone any actor."""
from __future__ import annotations

import numpy as np

from .text_to_speech import synth


def resample(x: np.ndarray, factor: float) -> np.ndarray:
    """Play back `factor` times slower (factor>1 lowers pitch and lengthens)."""
    n = int(len(x) * factor)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def comb(x: np.ndarray, sr: int, ms: float, fb: float) -> np.ndarray:
    d = max(1, int(sr * ms / 1000))
    y = x.copy()
    for i in range(d, len(y)):
        y[i] += fb * y[i - d]
    return y


def doom(x: np.ndarray, sr: int) -> np.ndarray:
    # low-passed copy an octave down for chest weight
    low = resample(x, 2.0)[: len(x)]
    low = np.convolve(low, np.ones(6) / 6, mode="same")
    y = x + 0.35 * np.pad(low, (0, len(x) - len(low)))
    y = comb(y, sr, 6.0, 0.38)                   # metallic mask resonance
    # throne-room reverb: a few decaying taps
    out = y.copy()
    for ms, g in ((70, 0.28), (130, 0.2), (210, 0.13), (320, 0.08)):
        d = int(sr * ms / 1000)
        out[d:] += g * y[:-d]
    out = np.tanh(1.6 * out)                      # gentle growl/saturation
    tail = np.zeros(int(0.35 * sr), np.float32)   # let reverb ring out
    out = np.concatenate([out, tail])
    return (0.9 * out / (np.abs(out).max() + 1e-9)).astype(np.float32)


EFFECTS = {"doom": doom}


def synth_with_effect(text, voice, rate, sr, effect=None, pitch=1.0):
    """pitch<1 lowers voice: render faster then play slower so tempo is preserved."""
    if not effect and pitch == 1.0:
        return synth(text, voice, rate, sr)
    y = synth(text, voice, int(rate / pitch), sr)
    if pitch != 1.0:
        y = resample(y, 1.0 / pitch)
    return EFFECTS[effect](y, sr) if effect else y


def jarvis(x: np.ndarray, sr: int) -> np.ndarray:
    """Clean 'AI butler' polish: a touch of air, a short precise room, no grit."""
    low = np.convolve(x, np.ones(12) / 12, mode="same")
    y = x + 0.30 * (x - low)                     # gentle high-frequency presence
    out = y.copy()
    for ms, g in ((18, 0.12), (41, 0.08), (73, 0.05)):   # tight early reflections
        d = int(sr * ms / 1000)
        out[d:] += g * y[:-d]
    out = np.tanh(1.1 * out)
    out = np.concatenate([out, np.zeros(int(0.12 * sr), np.float32)])
    return (0.9 * out / (np.abs(out).max() + 1e-9)).astype(np.float32)


EFFECTS["jarvis"] = jarvis
