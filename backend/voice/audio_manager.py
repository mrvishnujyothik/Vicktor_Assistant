"""Device-agnostic audio selection for macOS: built-in, USB, Bluetooth, display speakers."""
from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

try:  # sounddevice needs PortAudio; keep import soft so tests run anywhere
    import sounddevice as _sd
except Exception:  # pragma: no cover
    _sd = None

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "voice_settings.yaml"

_TRANSPORTS = {
    "bluetooth": "bluetooth", "usb": "usb", "builtin": "builtin", "displayport": "display",
    "hdmi": "display", "thunderbolt": "thunderbolt", "airplay": "airplay",
    "virtual": "virtual", "aggregate": "virtual",
}


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    max_input: int
    max_output: int
    default_samplerate: float
    transport: str = "unknown"  # builtin | usb | bluetooth | display | airplay | virtual | unknown

    @property
    def is_input(self) -> bool:
        return self.max_input > 0

    @property
    def is_output(self) -> bool:
        return self.max_output > 0


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def system_transports() -> Dict[str, str]:
    """Map device name -> transport using macOS system_profiler (best effort)."""
    try:
        out = subprocess.run(["system_profiler", "SPAudioDataType", "-json"],
                             capture_output=True, text=True, timeout=10).stdout
        res = {}
        for grp in json.loads(out).get("SPAudioDataType", []):
            for item in grp.get("_items", []):
                raw = str(item.get("coreaudio_device_transport", "")).lower()
                res[item.get("_name", "")] = next((v for k, v in _TRANSPORTS.items() if k in raw), "unknown")
        return res
    except Exception:
        return {}


class AudioManager:
    def __init__(self, config: Optional[dict] = None, backend=None, transports=None):
        self.config = config if config is not None else load_config()
        self._sd = backend if backend is not None else _sd
        if self._sd is None:
            raise RuntimeError("sounddevice/PortAudio unavailable")
        self._transport_fn = transports if transports is not None else system_transports
        self._watch_stop = threading.Event()
        # Held while an output stream is open. PortAudio must never be re-initialised under a live stream (that
        # freed memory the audio thread still used and crashed the whole process), so refresh() waits for it.
        self.pa_lock = threading.RLock()

    # -- discovery ---------------------------------------------------------
    def refresh(self) -> None:
        """PortAudio caches its device list; re-init to see hot-plugged devices.
        Only call while no stream is open."""
        if hasattr(self._sd, "_terminate"):
            with self.pa_lock:
                self._sd._terminate()
                self._sd._initialize()

    def list_devices(self) -> List[AudioDevice]:
        tr = self._transport_fn()
        return [AudioDevice(i, d["name"], int(d["max_input_channels"]), int(d["max_output_channels"]),
                            float(d["default_samplerate"]), tr.get(d["name"], "unknown"))
                for i, d in enumerate(self._sd.query_devices())]

    def _resolve(self, spec, want_input: bool) -> Optional[AudioDevice]:
        devs = [d for d in self.list_devices() if (d.is_input if want_input else d.is_output)]
        if isinstance(spec, str) and spec.lower() == "auto":
            spec = None
        if spec is not None:
            for d in devs:
                if d.index == spec or d.name == spec:
                    return d
            return None  # explicit choice not present -> don't silently substitute
        for pref in self.config.get("preferred_devices") or []:
            for d in devs:
                if str(pref).lower() in d.name.lower():
                    return d
        if self.config.get("follow_system_default", True):
            idx = self._sd.default.device[0 if want_input else 1]
            for d in devs:
                if d.index == idx:
                    return d
        return devs[0] if devs else None

    def input_device(self) -> Optional[AudioDevice]:
        return self._resolve(self.config.get("input_device"), True)

    def output_device(self) -> Optional[AudioDevice]:
        return self._resolve(self.config.get("output_device"), False)

    # -- hot-plug (does not touch PortAudio, so it is safe while streams are open) --
    def watch(self, on_change: Callable[[List[str]], None], interval: float = 3.0) -> threading.Thread:
        """Call on_change(sorted device names) when macOS's device set changes."""
        def snapshot():
            return sorted(self._transport_fn().keys())

        def loop():
            last = None
            while not self._watch_stop.is_set():
                try:
                    cur = snapshot()
                    if last is not None and cur != last:
                        on_change(cur)
                    last = cur
                except Exception:
                    pass
                self._watch_stop.wait(interval)
        t = threading.Thread(target=loop, daemon=True, name="audio-watch")
        t.start()
        return t

    def stop_watch(self) -> None:
        self._watch_stop.set()
