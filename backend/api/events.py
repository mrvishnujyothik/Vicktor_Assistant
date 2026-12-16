"""Thread-safe event bus: the assistant publishes, the UI (WebSocket) subscribes."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional
from collections import deque
from typing import Callable, Dict, List

KEEP_IN_HISTORY = {"heard", "reply", "action", "task", "persona", "note"}
STATE_KEYS = {"state", "persona", "muted", "devices", "pending", "task", "gate", "mode", "mood", "metrics", "brain", "style", "memory", "audio", "conv", "privacy", "utterance"}


class EventBus:
    def __init__(self, keep: int = 300, persist: Optional[Path] = None):
        self.history: deque = deque(maxlen=keep)
        self._persist = Path(persist) if persist else None
        if self._persist:
            self._load()
        self.state: Dict[str, object] = {"state": "starting", "persona": "vicktor", "muted": False,
                                         "pending": None, "task": None, "devices": {}, "gate": {},
                                         "mode": {"key": "normal", "label": "Normal"}, "mood": {"label": "unclear", "confidence": 0.0, "stated": False},
                                         "metrics": None, "brain": {"ok": True, "detail": ""}, "style": {}, "memory": {"count": 0}, "audio": None}
        self._subs: List[Callable[[dict], None]] = []
        self._lock = threading.Lock()
        self._last_level = 0.0

    # -- saved transcript (survives restarts and reloads; local file, last ~1000 lines kept) ----------------------
    def _load(self) -> None:
        try:
            lines = self._persist.read_text().splitlines()[-1000:]
            for ln in lines[-self.history.maxlen:]:
                self.history.append(json.loads(ln))
            if len(lines) >= 1000:
                self._persist.write_text("\n".join(lines) + "\n")
        except (OSError, ValueError):
            pass

    def _save(self, ev: dict) -> None:
        try:
            self._persist.parent.mkdir(parents=True, exist_ok=True)
            with open(self._persist, "a") as f:
                f.write(json.dumps(ev) + "\n")
            self._persist.chmod(0o600)
        except OSError:
            pass

    def emit(self, type: str, **data) -> None:
        if type == "level":                                  # high-rate meter: throttle, never stored
            now = time.monotonic()
            if now - self._last_level < 0.06:
                return
            self._last_level = now
        ev = {"type": type, "ts": time.time(), **data}
        with self._lock:
            if type in KEEP_IN_HISTORY:
                self.history.append(ev)
                if self._persist:
                    self._save(ev)
            if type in STATE_KEYS:
                self.state[type] = data.get("value", data.get("key", data))
            subs = list(self._subs)
        for cb in subs:
            try:
                cb(ev)
            except Exception:
                pass

    def subscribe(self, cb: Callable[[dict], None]) -> Callable[[], None]:
        with self._lock:
            self._subs.append(cb)

        def unsubscribe() -> None:
            with self._lock:
                if cb in self._subs:
                    self._subs.remove(cb)
        return unsubscribe

    def snapshot(self) -> dict:
        with self._lock:
            return {"state": dict(self.state), "history": list(self.history)}
