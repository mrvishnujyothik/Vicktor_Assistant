"""Replaceable speech providers, ordered fallback, and honest usage/privacy accounting.

Local first: nothing here sends audio anywhere. A provider flagged `cloud` is only ever built when `providers.allow_cloud: true`
in the config, every call to it is counted against a daily limit, and the dashboard shows that cloud processing is on.
Claude is different in kind: it is text-only (what you said, as text) and is counted and limited too.

To add a provider: write a class with the same method (`transcribe(audio)` for STT), add it to STT_PROVIDERS / TTS_PROVIDERS with its
licence and whether it is cloud, then list its name in `providers.stt` / `providers.tts` in config/voice_settings.yaml. See docs/AUDIO_STACK.md."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "usage.json"


class UsageTracker:
    """Per-day counters per provider, written to data/usage.json (0600). Limits: {provider: max_per_day}, 0/absent = unlimited."""

    def __init__(self, path: Optional[Path] = DEFAULT_PATH, limits: Optional[Dict[str, int]] = None, today: Callable[[], str] = lambda: time.strftime("%Y-%m-%d")):
        self.path, self.limits, self.today = path, dict(limits or {}), today
        self._lock = threading.Lock()
        self._d: Dict[str, Dict[str, Dict[str, float]]] = {}
        if path and Path(path).exists():
            try:
                self._d = json.loads(Path(path).read_text())
            except (OSError, ValueError):
                self._d = {}

    def record(self, provider: str, kind: str = "requests", units: float = 1, cloud: bool = False) -> None:
        with self._lock:
            day = self._d.setdefault(self.today(), {}).setdefault(provider, {"cloud": cloud})
            day[kind] = day.get(kind, 0) + units
            day["cloud"] = cloud or day.get("cloud", False)
            for old in sorted(self._d)[:-31]:
                del self._d[old]
            self._save()

    def count(self, provider: str, kind: str = "requests") -> float:
        with self._lock:
            return float(self._d.get(self.today(), {}).get(provider, {}).get(kind, 0))

    def allowed(self, provider: str) -> bool:
        lim = int(self.limits.get(provider, 0) or 0)
        return lim <= 0 or self.count(provider) < lim

    def summary(self) -> Dict:
        with self._lock:
            day = self._d.get(self.today(), {})
        return {"day": self.today(), "providers": {p: {k: v for k, v in d.items()} for p, d in day.items()}, "limits": self.limits}

    def _save(self) -> None:
        if not self.path:
            return
        try:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(str(self.path) + ".tmp")
            tmp.write_text(json.dumps(self._d))
            os.chmod(tmp, 0o600)
            tmp.replace(self.path)
        except OSError:
            pass                                             # accounting must never break a conversation


@dataclass(frozen=True)
class Provider:
    name: str
    licence: str
    cloud: bool
    factory: Callable[..., object]
    note: str = ""


def _faster_whisper(cfg: dict, model: str):
    from .speech_to_text import WhisperSTT
    return WhisperSTT(model, language=cfg.get("language", "en"), prompt=cfg.get("stt_prompt", "") or "",
                      retry_below=float(cfg.get("stt_retry_below", 0.72)), cpu_threads=int(cfg.get("stt_cpu_threads", 0)), second_mlx=cfg.get("stt_second_mlx", "") or "",
                      short_clip_s=float(cfg.get("stt_short_clip_s", 0.0)), th=cfg.get("stt_thresholds") or None)


STT_PROVIDERS: Dict[str, Provider] = {
    "faster-whisper": Provider("faster-whisper", "MIT (CTranslate2, MIT; Whisper models, MIT)", False, _faster_whisper,
                               "local, two-pass: fast model first, bigger model for doubtful clips"),
}
TTS_PROVIDERS: Dict[str, Provider] = {                       # chosen per persona voice string: "piper:<model>" or a macOS voice name
    "piper": Provider("piper", "GPL-3.0-or-later (piper-tts); voice models carry their own licences", False, lambda *a, **k: None, "local neural"),
    "macos-say": Provider("macos-say", "macOS system component", False, lambda *a, **k: None, "local, always available on a Mac"),
}


class FallbackSTT:
    """Tries providers in order; if one raises, the next transcribes the same audio. Looks like a single STT to the rest of the app."""

    def __init__(self, chain: List[object], names: List[str], on_event: Optional[Callable[[str, str], None]] = None,
                 usage: Optional[UsageTracker] = None, cloud: Optional[List[bool]] = None):
        assert chain, "at least one STT provider is required"
        self.chain, self.names, self.on_event, self.usage = chain, names, on_event, usage
        self.cloud = cloud or [False] * len(chain)
        self.failures = [0] * len(chain)

    def __getattr__(self, item):                              # set_multilingual, multilingual, ... belong to the primary
        return getattr(self.chain[0], item)

    def transcribe(self, audio):
        last = None
        for i, (p, n) in enumerate(zip(self.chain, self.names)):
            if self.cloud[i] and self.usage is not None and not self.usage.allowed(n):
                continue                                      # daily cap reached: skip this paid/remote provider
            try:
                out = p.transcribe(audio)
                if self.usage is not None:
                    self.usage.record(n, "requests", 1, cloud=self.cloud[i])
                if i and self.on_event:
                    self.on_event("stt_fallback", f"{self.names[0]} failed; {n} transcribed it")
                return out
            except Exception as e:                            # one provider failing must not stop you being heard
                self.failures[i] += 1
                last = e
                if self.on_event:
                    self.on_event("stt_error", f"{n}: {type(e).__name__}")
        raise RuntimeError(f"all speech recognisers failed ({', '.join(self.names)})") from last


def build_stt(cfg: dict, model: str, usage: Optional[UsageTracker] = None, on_event=None):
    """Instantiate the configured chain. A cloud provider is skipped unless providers.allow_cloud is true."""
    pc = cfg.get("providers") or {}
    chain, names, cloud = [], [], []
    for name in pc.get("stt") or ["faster-whisper"]:
        prov = STT_PROVIDERS.get(name)
        if prov is None:
            raise ValueError(f"unknown STT provider '{name}' (known: {', '.join(STT_PROVIDERS)})")
        if prov.cloud and not pc.get("allow_cloud", False):
            continue
        chain.append(prov.factory(cfg, model))
        names.append(name)
        cloud.append(prov.cloud)
    if not chain:
        raise ValueError("no usable STT provider (is providers.stt empty, or only cloud providers without allow_cloud?)")
    return chain[0] if len(chain) == 1 and not usage else FallbackSTT(chain, names, on_event, usage, cloud)


def privacy_summary(cfg: dict, brain: str, usage: UsageTracker) -> Dict:
    """What leaves this Mac, in plain words, for the dashboard."""
    pc = cfg.get("providers") or {}
    cloud_audio = [n for n in (pc.get("stt") or []) if STT_PROVIDERS.get(n, Provider("", "", False, None)).cloud] if pc.get("allow_cloud") else []
    return {"audio_leaves_mac": bool(cloud_audio), "cloud_audio_providers": cloud_audio,
            "text_to": brain, "allow_cloud": bool(pc.get("allow_cloud", False)),
            "usage": usage.summary()}
