"""Spoken reminders: "remind me in 20 minutes to stretch", "remind me at 5:30 pm to call home".

The idea of a small persistent scheduler comes from OpenJarvis (Apache-2.0); this is a minimal independent version: a SQLite
table, a time parser for the phrases people actually say, and a poller. Reminders survive a restart."""
import datetime as dt
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45, "sixty": 60}
_N = r"(\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty five|forty|sixty)"
_UNIT = {"second": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600, "day": 86400}
IN_RX = re.compile(r"\bin\s+(?:(half an hour)|" + _N + r"\s+(seconds?|minutes?|mins?|hours?|hrs?|days?)(?:\s+and\s+a\s+half)?)\b")
AT_RX = re.compile(r"\bat\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm|a m|p m)?\b")
TOMORROW = re.compile(r"\btomorrow\b")
LEAD = re.compile(r"^(?:please |can you |could you )?remind me\b[ ,]*")


def _num(tok: str) -> float:
    return float(tok) if tok[0].isdigit() else float(WORDS[tok])


def parse_reminder(text: str, now: dt.datetime) -> Optional[Tuple[dt.datetime, str]]:
    """(when, what) or None. The time can come before or after the thing: 'in an hour to X' / 'to X in an hour'."""
    t = re.sub(r"\s+", " ", text.lower().strip().rstrip(".!?"))
    if not LEAD.match(t):
        return None
    rest = LEAD.sub("", t, count=1)
    due, span = None, None
    m = IN_RX.search(rest)
    if m:
        secs = 1800.0 if m.group(1) else _num(m.group(2)) * _UNIT[m.group(3).rstrip("s") if m.group(3).rstrip("s") in _UNIT else m.group(3)[:3].rstrip("s")]
        if "and a half" in m.group(0):
            secs += _UNIT[m.group(3).rstrip("s")] / 2
        due, span = now + dt.timedelta(seconds=secs), m.span()
    else:
        m = AT_RX.search(rest)
        if m:
            h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(" ", "")
            if ap == "pm" and h < 12:
                h += 12
            if ap == "am" and h == 12:
                h = 0
            if h > 23 or mi > 59:
                return None
            if ap or h > 12 or h == 0:
                due = now.replace(hour=h, minute=mi, second=0, microsecond=0)
                if TOMORROW.search(rest) or due <= now:
                    due += dt.timedelta(days=1)
            else:                                           # "at 3": the next 3 o'clock, morning or afternoon, but not in the small hours
                base = now.replace(minute=mi, second=0, microsecond=0)
                cands = [base.replace(hour=hh) + dt.timedelta(days=d) for d in (0, 1) for hh in (h % 12, h % 12 + 12) if hh >= 6]
                due = min(c for c in cands if c > now and (not TOMORROW.search(rest) or c.date() > now.date()))
            span = m.span()
    if due is None:
        return None
    what = (rest[:span[0]] + " " + rest[span[1]:]).strip()
    what = TOMORROW.sub("", what)
    what = re.sub(r"^(?:to|that|about)\s+", "", re.sub(r"\s+", " ", what).strip(" ,"))
    what = re.sub(r"\s+(?:to|that)$", "", what).strip()
    return (due, what or "something you asked me to remind you about")


class ReminderStore:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("CREATE TABLE IF NOT EXISTS reminders (id INTEGER PRIMARY KEY, due REAL, text TEXT, done INTEGER DEFAULT 0)")
            self.db.commit()

    def add(self, due: dt.datetime, text: str) -> int:
        with self.lock:
            cur = self.db.execute("INSERT INTO reminders (due, text) VALUES (?, ?)", (due.timestamp(), text[:300]))
            self.db.commit()
            return cur.lastrowid

    def open(self) -> List[Tuple[int, float, str]]:
        with self.lock:
            return self.db.execute("SELECT id, due, text FROM reminders WHERE done = 0 ORDER BY due").fetchall()

    def due(self, now: float) -> List[Tuple[int, float, str]]:
        return [r for r in self.open() if r[1] <= now]

    def finish(self, rid: int) -> None:
        with self.lock:
            self.db.execute("UPDATE reminders SET done = 1 WHERE id = ?", (rid,))
            self.db.commit()

    def clear(self) -> int:
        with self.lock:
            n = self.db.execute("UPDATE reminders SET done = 1 WHERE done = 0").rowcount
            self.db.commit()
            return n


class ReminderScheduler:
    """Checks the store every few seconds and calls `notify(text)` once per due reminder."""

    def __init__(self, store: ReminderStore, notify: Callable[[str], None], clock: Callable[[], float] = time.time, every: float = 5.0):
        self.store, self.notify, self.clock, self.every = store, notify, clock, every
        self._stop = threading.Event()

    def tick(self) -> int:
        fired = 0
        for rid, _due, text in self.store.due(self.clock()):
            self.store.finish(rid)                     # mark first: a crash in notify must never repeat it forever
            try:
                self.notify(text)
            except Exception:
                pass
            fired += 1
        return fired

    def start(self) -> None:
        def loop():
            while not self._stop.wait(self.every):
                self.tick()
        threading.Thread(target=loop, daemon=True, name="reminders").start()

    def stop(self) -> None:
        self._stop.set()


def describe_when(due: dt.datetime, now: dt.datetime) -> str:
    mins = round((due - now).total_seconds() / 60)
    if mins < 1:
        return "in under a minute"
    if mins < 90:
        return f"in {mins} minute{'s' if mins != 1 else ''}"
    return "at " + due.strftime("%-I:%M %p") + (" tomorrow" if due.date() > now.date() else "")
