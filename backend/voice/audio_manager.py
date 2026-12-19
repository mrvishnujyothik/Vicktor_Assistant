"""Device-agnostic audio selection for macOS: built-in, USB, Bluetooth, display speakers."""
from __future__ import annotations

import json
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

try:  # sounddevice needs PortAudio; keep import soft so tests run anywhere
    import sounddevice as _sd
except Exception:  # pragma: no cover
    _sd = None

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "voice_settings.yaml"
PREFS_PATH = Path(__file__).resolve().parents[2] / "data" / "audio_prefs.json"
MODES = ("auto", "preferred", "manual")
# when the system default is not usable, which kind of device is the better stand-in (lower = better)
_RANK = {"usb": 1, "bluetooth": 2, "thunderbolt": 3, "display": 4, "builtin": 5, "airplay": 6, "unknown": 7, "virtual": 9}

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
    """Finds every microphone / speaker macOS offers (built-in, USB, Bluetooth, wired, HDMI / DisplayPort monitors ...) and picks
    the best ones. Three selection modes:
      auto       keep whatever macOS is using now; if it disappears, take the best other device
      preferred  your saved list of names first, then auto
      manual     exactly the input / output you chose (never substituted silently: the caller is told it is missing)
    Nothing here knows about a particular brand."""

    def __init__(self, config: Optional[dict] = None, backend=None, transports=None, prefs_path=None):
        loaded_cfg = config is None
        self.config = config if config is not None else load_config()
        self._sd = backend if backend is not None else _sd
        if self._sd is None:
            raise RuntimeError("sounddevice/PortAudio unavailable")
        self._transport_fn = transports if transports is not None else system_transports
        self._watch_stop = threading.Event()
        # Held while an output stream is open. PortAudio must never be re-initialised under a live stream (that
        # freed memory the audio thread still used and crashed the whole process), so refresh() waits for it.
        self.pa_lock = threading.RLock()
        self._bad: Dict[tuple, float] = {}                 # (input|output, name) -> demoted until (monotonic)
        self.events: deque = deque(maxlen=80)              # device history for the dashboard
        self.event_cb: Optional[Callable[[dict], None]] = None
        self._sel_cbs: List[Callable[[], None]] = []
        self._active: Dict[str, Optional[str]] = {"input": "?", "output": "?"}      # "?" = not known yet, so the first "none" is announced too
        self.prefs_path = Path(prefs_path) if prefs_path else (PREFS_PATH if loaded_cfg else None)
        self._load_prefs()

    # -- saved choices (set from the dashboard; survive restarts) -------------------------------------
    def _load_prefs(self) -> None:
        if not self.prefs_path:
            return
        try:
            prefs = json.loads(self.prefs_path.read_text())
            for k in ("audio_mode", "input_device", "output_device", "preferred_devices"):
                if k in prefs:
                    self.config[k] = prefs[k]
        except (OSError, ValueError):
            pass

    def _save_prefs(self) -> None:
        if not self.prefs_path:
            return
        try:
            self.prefs_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.prefs_path.write_text(json.dumps({k: self.config.get(k) for k in
                                                   ("audio_mode", "input_device", "output_device", "preferred_devices")}, indent=1))
            self.prefs_path.chmod(0o600)
        except OSError:
            pass

    @property
    def mode(self) -> str:
        m = self.config.get("audio_mode")
        return m if m in MODES else "legacy"                # legacy: explicit device > preferred list > system default

    def set_selection(self, mode: str, input_device=None, output_device=None, preferred=None) -> None:
        """Change the selection live (no restart). The listener re-opens the microphone on the new choice."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.config["audio_mode"] = mode
        if mode == "manual":
            self.config["input_device"] = input_device if input_device not in ("", "auto") else None
            self.config["output_device"] = output_device if output_device not in ("", "auto") else None
        else:
            self.config["input_device"] = self.config["output_device"] = None
        if preferred is not None:
            self.config["preferred_devices"] = [p for p in preferred if p]
        elif mode == "preferred" and (input_device or output_device):
            self.config["preferred_devices"] = [d for d in (output_device, input_device) if d and d != "auto"]
        self._bad.clear()
        self._save_prefs()
        self.emit("selection", mode=mode, input=self.config.get("input_device"), output=self.config.get("output_device"))
        for cb in list(self._sel_cbs):
            try:
                cb()
            except Exception:
                pass

    def on_selection(self, cb: Callable[[], None]) -> None:
        self._sel_cbs.append(cb)

    # -- events ----------------------------------------------------------------------------------------
    def emit(self, kind: str, **data) -> None:
        ev = {"t": time.strftime("%H:%M:%S"), "kind": kind, **data}
        self.events.append(ev)
        if self.event_cb:
            try:
                self.event_cb(ev)
            except Exception:
                pass

    def note_active(self, side: str, dev: Optional[AudioDevice]) -> None:
        """Record which device is really in use; a change is announced (and a comeback is called a recovery)."""
        name = dev.name if dev else None
        if name == self._active.get(side):
            return
        prev, self._active[side] = self._active.get(side), name
        if prev == "?":
            prev = None
        if name is None:
            self.emit(f"{side}_unavailable", was=prev)
        else:
            self.emit(f"{side}_active", name=name, transport=dev.transport, was=prev)

    def mark_bad(self, side: str, dev: AudioDevice, seconds: float = 10.0) -> None:
        self._bad[(side, dev.name)] = time.monotonic() + seconds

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

    def candidates(self, want_input: bool) -> List[AudioDevice]:
        """Devices to try, best first. Empty in manual mode when the chosen device is not connected."""
        side = "input" if want_input else "output"
        devs = [d for d in self.list_devices() if (d.is_input if want_input else d.is_output)]
        spec = self.config.get(f"{side}_device")
        if self.mode in ("manual", "legacy") and spec not in (None, "", "auto"):
            return [d for d in devs if d.index == spec or d.name == spec][:1]       # never substitute for an explicit choice
        order: List[AudioDevice] = []

        def add(d: AudioDevice) -> None:
            if d not in order:
                order.append(d)
        if self.mode in ("preferred", "legacy"):
            for pref in self.config.get("preferred_devices") or []:
                for d in devs:
                    if str(pref).lower() in d.name.lower():
                        add(d)
        if self.config.get("follow_system_default", True):
            idx = self._sd.default.device[0 if want_input else 1]
            for d in devs:
                if d.index == idx:
                    add(d)
        for d in sorted(devs, key=lambda d: (_RANK.get(d.transport, 7), d.index)):
            add(d)
        now = time.monotonic()
        healthy = [d for d in order if self._bad.get((side, d.name), 0) <= now]
        return healthy + [d for d in order if d not in healthy]                     # a recently failed device goes last, not away

    def input_candidates(self) -> List[AudioDevice]:
        return self.candidates(True)

    def output_candidates(self) -> List[AudioDevice]:
        return self.candidates(False)

    def input_device(self) -> Optional[AudioDevice]:
        c = self.candidates(True)
        return c[0] if c else None

    def output_device(self) -> Optional[AudioDevice]:
        c = self.candidates(False)
        return c[0] if c else None

    def wait_for_input(self, timeout: Optional[float] = None, poll: float = 2.0,
                       on_wait: Optional[Callable[[float], None]] = None,
                       sleep: Callable[[float], None] = time.sleep) -> Optional[AudioDevice]:
        """Block until a microphone exists (re-scanning for hot-plugged devices).
        Returns it, or None if `timeout` seconds pass first. on_wait(seconds_waited) is called each poll."""
        waited = 0.0
        while True:
            dev = self.input_device()
            if dev is not None:
                return dev
            if timeout is not None and waited >= timeout:
                return None
            if on_wait:
                on_wait(waited)
            sleep(poll)
            waited += poll
            try:
                self.refresh()
            except Exception:
                pass

    def status(self) -> dict:
        """Everything the dashboard's audio panel shows: real devices, the ones in use, the mode, recent events."""
        devs = self.list_devices()
        cin, cout = self.input_device(), self.output_device()
        return {
            "mode": self.mode if self.mode != "legacy" else ("manual" if self.config.get("input_device") or self.config.get("output_device")
                                                              else "preferred" if self.config.get("preferred_devices") else "auto"),
            "input": cin.name if cin else None, "output": cout.name if cout else None,
            "input_transport": cin.transport if cin else None, "output_transport": cout.transport if cout else None,
            "devices": [{"name": d.name, "transport": d.transport, "input": d.is_input, "output": d.is_output} for d in devs],
            "chosen": {"input": self.config.get("input_device"), "output": self.config.get("output_device")},
            "preferred": self.config.get("preferred_devices") or [],
            "events": list(self.events)[-40:],
        }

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
                        for n in sorted(set(cur) - set(last)):
                            self.emit("device_connected", name=n)
                        for n in sorted(set(last) - set(cur)):
                            self.emit("device_disconnected", name=n)
                        self._bad.clear()                      # a changed device set deserves a fresh look at everything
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

    # -- real checks: actual capture and actual playback, per device -----------------------------------
    def test_input(self, dev: Optional[AudioDevice] = None, seconds: float = 1.5) -> dict:
        """Record from a microphone and report how loud it was. Success means samples really arrived."""
        import numpy as np
        dev = dev or self.input_device()
        if dev is None:
            return {"ok": False, "device": None, "error": "no microphone available"}
        try:
            warm = 0.7                                      # CoreAudio hands out exact zeros for the first moments of a new stream
            with self.pa_lock:
                rec = self._sd.rec(int((seconds + warm) * 16000), samplerate=16000, channels=1, device=dev.index, dtype="float32")
                self._sd.wait()
            x = np.asarray(rec).reshape(-1)[int(warm * 16000):]
            rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
            db = round(20 * float(np.log10(max(rms, 1e-9))), 1)
            return {"ok": x.size > 0 and bool(np.isfinite(x).all()), "device": dev.name, "level_dbfs": db, "silent": db < -70.0}
        except Exception as e:
            self.mark_bad("input", dev)
            return {"ok": False, "device": dev.name, "error": type(e).__name__}

    def test_output(self, dev: Optional[AudioDevice] = None, volume: float = 0.15) -> dict:
        """Play a short two-note chime through a speaker. 'ok' means the device accepted the audio without error; whether
        you could hear it is for you (or a microphone in the room) to confirm."""
        import numpy as np
        dev = dev or self.output_device()
        if dev is None:
            return {"ok": False, "device": None, "error": "no speaker available"}
        sr = 44100
        t = np.arange(int(sr * 0.35)) / sr
        env = np.minimum(1, np.minimum(t / 0.03, (t[-1] - t) / 0.08))
        chime = np.concatenate([np.sin(2 * np.pi * 660 * t) * env, np.sin(2 * np.pi * 880 * t) * env]).astype(np.float32) * volume
        try:
            with self.pa_lock:
                if hasattr(self._sd, "OutputStream"):
                    with self._sd.OutputStream(samplerate=sr, device=dev.index, channels=1, dtype="float32") as out:
                        out.write(chime.reshape(-1, 1))
                else:
                    self._sd.play(chime, samplerate=sr, device=dev.index)
                    self._sd.wait()
            return {"ok": True, "device": dev.name}
        except Exception as e:
            self.mark_bad("output", dev)
            return {"ok": False, "device": dev.name, "error": type(e).__name__}
