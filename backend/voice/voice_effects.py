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


def lowpass(x: np.ndarray, sr: int, fc: float, taps: int = 255) -> np.ndarray:
    """Linear-phase windowed-sinc low-pass (no phase smear, so speech stays crisp)."""
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * fc / sr * n) * np.hamming(taps)
    return np.convolve(x, h / h.sum(), mode="same").astype(np.float32)


def presence(x: np.ndarray, sr: int, amount: float = 0.5) -> np.ndarray:
    """Lift the 1.5-5 kHz consonant band: the single biggest intelligibility win for synthetic voices."""
    band = lowpass(x, sr, 5000) - lowpass(x, sr, 1500)
    return x + amount * band


def compress(x: np.ndarray, sr: int, thresh: float = 0.25, ratio: float = 3.0) -> np.ndarray:
    """Feed-forward compressor: evens out quiet syllables so they are not lost, then makes up gain."""
    env = np.abs(x)
    k = np.exp(-1.0 / (0.01 * sr))
    smooth = np.empty_like(env)
    acc = 0.0
    for i, v in enumerate(env):          # one-pole attack/release envelope follower
        acc = v if v > acc else k * acc + (1 - k) * v
        smooth[i] = acc
    gain = np.where(smooth > thresh, (thresh + (smooth - thresh) / ratio) / (smooth + 1e-9), 1.0)
    return (x * gain).astype(np.float32)


def _finish(y: np.ndarray, sr: int, tail_s: float) -> np.ndarray:
    y = np.concatenate([y, np.zeros(int(tail_s * sr), np.float32)])
    return (0.9 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def doom(x: np.ndarray, sr: int) -> np.ndarray:
    """Heavier, armoured voice that stays intelligible: the speech itself is left untouched
    (no resampling, no heavy comb/clipping); weight and menace are layered *under* it."""
    sub = resample(lowpass(x, sr, 350), 2.0)[: len(x)]            # octave-down chest layer
    sub = np.pad(sub, (0, len(x) - len(sub)))
    y = presence(x, sr, 0.6) + 0.22 * sub
    mask = np.zeros_like(y)                                        # faint metallic helmet resonance
    d = max(1, int(sr * 0.0045))
    mask[d:] = 0.10 * y[:-d]
    y = y + mask
    out = y.copy()
    for ms, g in ((55, 0.09), (110, 0.05)):                        # short, dry hall - not a cathedral
        d = int(sr * ms / 1000)
        out[d:] += g * y[:-d]
    return _finish(compress(out, sr, 0.3, 3.0), sr, 0.25)


EFFECTS = {"doom": doom}


def synth_with_effect(text, voice, rate, sr, effect=None, pitch=1.0, pbas=None):
    """Render with macOS `say`, then apply an effect chain.
    Prefer `pbas` (the synthesizer's own base pitch, no resampling, so no artefacts) to deepen a voice;
    `pitch` (<1) is the legacy resampling method and costs clarity."""
    if pbas is not None:
        text = f"[[pbas {int(pbas)}]] {text}"
    if not effect and pitch == 1.0:
        return synth(text, voice, rate, sr)
    y = synth(text, voice, int(rate / pitch), sr)
    if pitch != 1.0:
        y = resample(y, 1.0 / pitch)
    return EFFECTS[effect](y, sr) if effect else y


def jarvis(x: np.ndarray, sr: int) -> np.ndarray:
    """Clean 'AI butler' polish: crisp consonants, even level, a hint of room. Nothing that smears words."""
    y = presence(x, sr, 0.35)
    out = y.copy()
    d = int(sr * 0.022)
    out[d:] += 0.07 * y[:-d]
    return _finish(compress(out, sr, 0.3, 2.5), sr, 0.1)


EFFECTS["jarvis"] = jarvis
