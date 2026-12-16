"""EMEET device detection, input/output selection, hot-plug watching."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import yaml

try:  # sounddevice needs PortAudio; keep import soft so tests run anywhere
    import sounddevice as _sd
except Exception:  # pragma: no cover
    _sd = None

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "voice_settings.yaml"


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    max_input: int
    max_output: int
    default_samplerate: float

    @property
    def is_input(self) -> bool:
        return self.max_input > 0

    @property
    def is_output(self) -> bool:
        return self.max_output > 0


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


class AudioManager:
    def __init__(self, config: Optional[dict] = None, backend=None):
        self.config = config if config is not None else load_config()
        self._sd = backend if backend is not None else _sd
        if self._sd is None:
            raise RuntimeError("sounddevice/PortAudio unavailable")
        self._watch_stop = threading.Event()

    # -- discovery ---------------------------------------------------------
    def refresh(self) -> None:
        """PortAudio caches its device list; re-init to see hot-plugged devices."""
        if hasattr(self._sd, "_terminate"):
            self._sd._terminate()
            self._sd._initialize()

    def list_devices(self) -> List[AudioDevice]:
        out = []
        for i, d in enumerate(self._sd.query_devices()):
            out.append(AudioDevice(i, d["name"], int(d["max_input_channels"]),
                                   int(d["max_output_channels"]),
                                   float(d["default_samplerate"])))
        return out

    def _resolve(self, spec, want_input: bool) -> Optional[AudioDevice]:
        devs = [d for d in self.list_devices() if (d.is_input if want_input else d.is_output)]
        if spec is not None:
            for d in devs:
                if d.index == spec or d.name == spec:
                    return d
            return None  # explicit choice not present -> don't silently substitute
        pref = str(self.config.get("preferred_device_name", "")).lower()
        for d in devs:
            if pref and pref in d.name.lower():
                return d
        # fall back to system default
        default = self._sd.default.device
        idx = default[0 if want_input else 1]
        for d in devs:
            if d.index == idx:
                return d
        return devs[0] if devs else None

    def input_device(self) -> Optional[AudioDevice]:
        return self._resolve(self.config.get("input_device"), True)

    def output_device(self) -> Optional[AudioDevice]:
        return self._resolve(self.config.get("output_device"), False)

    def emeet_present(self) -> bool:
        pref = str(self.config.get("preferred_device_name", "")).lower()
        return any(pref in d.name.lower() for d in self.list_devices())

    # -- hot-plug ----------------------------------------------------------
    def watch(self, on_change: Callable[[List[str]], None], interval: float = 2.0) -> threading.Thread:
        """Call on_change(device_names) whenever the device set changes."""
        def loop():
            last = None
            while not self._watch_stop.is_set():
                try:
                    self.refresh()
                    names = sorted(d.name + ("/in" if d.is_input else "") + ("/out" if d.is_output else "")
                                   for d in self.list_devices())
                    if last is not None and names != last:
                        on_change(names)
                    last = names
                except Exception:
                    pass
                self._watch_stop.wait(interval)
        t = threading.Thread(target=loop, daemon=True, name="audio-watch")
        t.start()
        return t

    def stop_watch(self) -> None:
        self._watch_stop.set()
