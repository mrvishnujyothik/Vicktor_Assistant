"""Real latency measurements per stage, kept in memory: p50/p95/p99 over the last N samples. Nothing here is simulated;
a stage with no samples reports None, never a made-up number."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

import numpy as np

TARGET_FIRST_AUDIO = 1.5
STAGES = ("stt", "claude_first", "first_audio", "end_to_end_local", "barge_in")


class Metrics:
    def __init__(self, keep: int = 500):
        self._d: Dict[str, Deque[float]] = {}
        self.keep, self._lock = keep, threading.Lock()
        self.errors: Deque[Dict] = deque(maxlen=50)
        self.recoveries: Deque[Dict] = deque(maxlen=50)
        self.event_sink = None                # optional callable(kind, what): errors and recoveries are kept by the telemetry store too
        self.sink = None                      # optional callable(stage, seconds): the telemetry store keeps every sample across sessions

    def record(self, stage: str, seconds: float) -> None:
        if seconds is None or seconds < 0 or seconds > 600:
            return
        with self._lock:
            self._d.setdefault(stage, deque(maxlen=self.keep)).append(float(seconds))
        if self.sink is not None:
            try:
                self.sink(stage, float(seconds))
            except Exception:                              # noqa: BLE001
                pass

    def event(self, kind: str, what: str) -> None:
        rec = {"t": time.strftime("%H:%M:%S"), "what": what[:160]}
        with self._lock:
            (self.errors if kind == "error" else self.recoveries).append(rec)
        if self.event_sink is not None:
            try:
                self.event_sink(kind, what[:160])
            except Exception:                              # noqa: BLE001
                pass

    def summary(self) -> Dict:
        out: Dict[str, Optional[Dict[str, float]]] = {}
        with self._lock:
            for stage, d in self._d.items():
                a = np.array(d)
                out[stage] = {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
                              "p99": round(float(np.percentile(a, 99)), 3), "last": round(float(a[-1]), 3)}
            fa = np.array(self._d.get("first_audio", []))
            within = round(float((fa <= TARGET_FIRST_AUDIO).mean()), 3) if fa.size else None
            return {"stages": out, "target_first_audio": TARGET_FIRST_AUDIO, "within_target": within,
                    "errors": list(self.errors)[-8:], "recoveries": list(self.recoveries)[-8:]}
