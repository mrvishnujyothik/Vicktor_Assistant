"""What you allow the improvement engine to do, and how much of it has been used today.

The settings file can be made *stricter* by voice or from the console, but it can only be made *looser* by hand (scripts/daie.py): no
conversation, and nothing the assistant does to itself, can raise its own autonomy or its spending limits."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
LEVELS = {1: "learning only", 2: "may adjust approved settings", 3: "may prepare upgrade candidates", 4: "may deploy, only with your approval"}
DEFAULTS = {"level": 1, "auto_develop": False, "auto_adapt": False, "research_per_day": 3, "develop_per_day": 1,
            "idle_minutes": 10, "cpu_limit": 0.6, "hours": "00:00-24:00", "web_research": False}
LOOSER = {"level", "auto_develop", "auto_adapt", "research_per_day", "develop_per_day", "cpu_limit", "web_research"}


class DaieSettings:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or ROOT / "data" / "daie_settings.json")

    def all(self) -> Dict:
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, ValueError):
            raw = {}
        out = dict(DEFAULTS)
        out.update({k: v for k, v in raw.items() if k in DEFAULTS and type(v) is type(DEFAULTS[k])})
        out["level"] = min(4, max(1, int(out["level"])))
        return out

    def get(self, key: str):
        return self.all()[key]

    def _save(self, d: Dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(d, indent=1))

    def tighten(self, key: str, value) -> str:
        """Voice and console path: only a stricter value is accepted."""
        cur = self.all()
        if key not in DEFAULTS or type(value) is not type(DEFAULTS[key]):
            return "I don't have a setting like that."
        stricter = (value < cur[key]) if isinstance(value, (int, float)) and not isinstance(value, bool) else (value is False)
        if key in LOOSER and not stricter and value != cur[key]:
            return f"I can't raise {key.replace('_', ' ')} myself. That has to be done by hand with scripts/daie.py."
        cur[key] = value
        self._save(cur)
        return "Done."

    def set(self, key: str, value) -> str:
        """Command-line path (a person at the keyboard): any valid value."""
        cur = self.all()
        if key not in DEFAULTS or type(value) is not type(DEFAULTS[key]):
            return "unknown setting or wrong type"
        cur[key] = value
        self._save(cur)
        return "ok"

    def in_hours(self, now: Optional[float] = None) -> bool:
        try:
            a, b = self.get("hours").split("-")
            lt = time.localtime(now if now is not None else time.time())
            cur = lt.tm_hour * 60 + lt.tm_min
            h1, m1 = (int(x) for x in a.split(":"))
            h2, m2 = (int(x) for x in b.split(":"))
            lo, hi = h1 * 60 + m1, h2 * 60 + m2
            return lo <= cur < hi if lo < hi else (cur >= lo or cur < hi)
        except (ValueError, TypeError):
            return True


class Usage:
    """Counts the Claude requests the improvement engine itself makes, per day. The subscription does not report tokens, so the unit is
    requests (a development run counts as 5, because it can make many). This is a ceiling on *my own* work, not a bill."""
    UNITS = {"research": 1, "develop": 5}

    def __init__(self, path: Optional[Path] = None, settings: Optional[DaieSettings] = None, clock: Callable[[], float] = time.time):
        self.path, self.settings, self.clock = Path(path or ROOT / "data" / "daie_usage.json"), settings or DaieSettings(), clock

    def _day(self) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(self.clock()))

    def _read(self) -> Dict:
        try:
            d = json.loads(self.path.read_text())
        except (OSError, ValueError):
            d = {}
        return d if d.get("day") == self._day() else {"day": self._day(), "research": 0, "develop": 0}

    def used(self, kind: str) -> int:
        return int(self._read().get(kind, 0))

    def limit(self, kind: str) -> int:
        return int(self.settings.get(f"{kind}_per_day"))

    def allow(self, kind: str) -> bool:
        return self.used(kind) < self.limit(kind)

    def spend(self, kind: str) -> None:
        d = self._read()
        d[kind] = int(d.get(kind, 0)) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(d))

    def summary(self) -> Dict[str, Dict[str, int]]:
        return {k: {"used": self.used(k), "limit": self.limit(k)} for k in self.UNITS}
