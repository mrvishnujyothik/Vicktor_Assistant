"""Thread-safe event bus: the assistant publishes, the UI (WebSocket) subscribes."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Dict, List

KEEP_IN_HISTORY = {"heard", "reply", "action", "task", "persona", "note"}
STATE_KEYS = {"state", "persona", "muted", "devices", "pending", "task", "gate"}


class EventBus:
    def __init__(self, keep: int = 300):
        self.history: deque = deque(maxlen=keep)
        self.state: Dict[str, object] = {"state": "starting", "persona": "vicktor", "muted": False,
                                         "pending": None, "task": None, "devices": {}, "gate": {}}
        self._subs: List[Callable[[dict], None]] = []
        self._lock = threading.Lock()
        self._last_level = 0.0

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
