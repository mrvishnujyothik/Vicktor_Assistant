"""Ear-tuning for persona voices: relative adjustments ('deeper', 'slower', 'metal+' ...) that are
saved to config/voice_tuning.yaml and picked up by the Speaker. Nothing here needs a model."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import yaml

PATH = Path(__file__).resolve().parents[2] / "config" / "voice_tuning.yaml"

# name -> (lo, hi) hard limits so no combination can wreck intelligibility
LIMITS = {"pitch_mult": (0.78, 1.15), "rate": (110, 220), "sub": (0.0, 0.6), "mask": (0.0, 0.45),
          "reverb": (0.0, 3.0), "presence_amt": (0.2, 1.4)}
FX_KEYS = ("sub", "mask", "reverb", "presence_amt")

# command -> (key, additive step or multiplicative factor, mode)
COMMANDS = {
    "deeper": ("pitch_mult", 0.94, "mul"), "higher": ("pitch_mult", 1 / 0.94, "mul"),
    "slower": ("rate", -12, "add"), "faster": ("rate", 12, "add"),
    "heavier": ("sub", 0.07, "add"), "lighter": ("sub", -0.07, "add"),
    "metal+": ("mask", 0.06, "add"), "metal-": ("mask", -0.06, "add"),
    "reverb+": ("reverb", 0.5, "add"), "reverb-": ("reverb", -0.5, "add"),
    "clearer": ("presence_amt", 0.2, "add"), "softer": ("presence_amt", -0.2, "add"),
}
DEFAULTS = {"pitch_mult": 1.0, "sub": 0.35, "mask": 0.10, "reverb": 1.0, "presence_amt": 0.4}

PRESETS = {  # name -> tuning dict (relative to the persona's own voice)
    "A current": {},
    "B deeper": {"pitch_mult": 0.92, "sub": 0.45},
    "C very deep": {"pitch_mult": 0.84, "sub": 0.5, "rate": 142},
    "D slow menace": {"pitch_mult": 0.90, "rate": 135, "sub": 0.45, "reverb": 1.6},
    "E crisp command": {"presence_amt": 0.8, "reverb": 0.5, "rate": 160, "pitch_mult": 0.95},
    "F throne room": {"reverb": 2.4, "pitch_mult": 0.90, "rate": 140, "sub": 0.45},
}


def _read() -> dict:
    try:
        return yaml.safe_load(PATH.read_text()) or {}
    except FileNotFoundError:
        return {}


def load_tuning(key: str, path: Optional[Path] = None) -> dict:
    if path is not None:
        try:
            return (yaml.safe_load(path.read_text()) or {}).get(key, {}) or {}
        except FileNotFoundError:
            return {}
    return _read().get(key, {}) or {}


def save_tuning(key: str, tuning: dict, path: Path = PATH) -> None:
    data = {}
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
    if tuning:
        data[key] = tuning
    else:
        data.pop(key, None)
    path.write_text("# Saved by scripts/voice_tuner.py - delete a persona's block to reset it.\n" + yaml.safe_dump(data))


def fx_params(key: str) -> dict:
    t = load_tuning(key)
    return {k: float(t[k]) for k in FX_KEYS if k in t}


def clamp(k: str, v: float) -> float:
    lo, hi = LIMITS[k]
    return max(lo, min(hi, v))


def apply_command(tuning: Dict, cmd: str, base: Optional[Dict] = None) -> Dict:
    """Return a new tuning dict with one command applied (unknown command -> ValueError).
    `base` supplies the persona's own starting values (e.g. {"rate": 158})."""
    if cmd not in COMMANDS:
        raise ValueError(f"unknown command {cmd!r}; try: {', '.join(COMMANDS)}")
    k, amt, mode = COMMANDS[cmd]
    out = dict(tuning)
    cur = out.get(k, (base or {}).get(k, DEFAULTS.get(k, 170 if k == "rate" else 1.0)))
    out[k] = round(clamp(k, cur * amt if mode == "mul" else cur + amt), 3)
    return out
