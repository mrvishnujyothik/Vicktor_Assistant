"""The trusted recovery mechanism: a kill switch and a crash-loop guard.

These live in backend/policy/, which the self-improvement engine can never edit (see NEVER in self_improver.py), and they can only
make the system *safer*: engaging them switches autonomous work off, nothing here can switch anything on by itself.
  * KillSwitch: one file. While it exists, no autonomous task starts and nothing is deployed. You engage it by voice or from the
    console; releasing it is a deliberate act (a confirmed voice command or the CLI).
  * BootGuard: counts starts that never reached a healthy state. After three in a row the assistant starts in SAFE MODE: the
    last known-good behaviour, no tuned settings, no self-improvement, until you clear it."""
from __future__ import annotations

import atexit
import json
import time
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
CRASH_LIMIT = 3


class KillSwitch:
    def __init__(self, path: Optional[Path] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = Path(path or ROOT / "data" / "kill_switch"), clock

    def is_on(self) -> bool:
        return self.path.exists()

    def reason(self) -> str:
        try:
            return json.loads(self.path.read_text()).get("reason", "")
        except (OSError, ValueError):
            return ""

    def engage(self, reason: str = "stopped by you") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"since": time.strftime("%Y-%m-%d %H:%M", time.localtime(self.clock())), "reason": reason[:120]}))
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def release(self) -> None:
        try:
            self.path.unlink()
        except OSError:
            pass


class BootGuard:
    """begin() at start-up, healthy() once the assistant has been running well; a clean exit also counts as healthy. A start that is neither
    (a crash, a kill) leaves the counter up, and the third in a row means safe mode."""

    def __init__(self, path: Optional[Path] = None, limit: int = CRASH_LIMIT):
        self.path, self.limit = Path(path or ROOT / "data" / "boot_guard.json"), limit
        self.bad_starts = 0

    def _read(self) -> int:
        try:
            return int(json.loads(self.path.read_text()).get("bad_starts", 0))
        except (OSError, ValueError):
            return 0

    def _write(self, n: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"bad_starts": n}))

    def begin(self, register_exit: bool = True) -> bool:
        """Returns True when this start is in safe mode."""
        self.bad_starts = self._read() + 1
        self._write(self.bad_starts)
        if register_exit:
            atexit.register(self.healthy)
        return self.safe

    @property
    def safe(self) -> bool:
        return self.bad_starts >= self.limit

    def healthy(self) -> None:
        if not self.safe:                      # leaving safe mode is deliberate: clear() or the CLI, never a lucky boot
            self._write(0)

    def clear(self) -> None:
        self.bad_starts = 0
        self._write(0)
