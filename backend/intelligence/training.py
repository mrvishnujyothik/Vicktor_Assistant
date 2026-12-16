"""What Vicktor learns from you.

Two kinds of memory, both plain files you can read and delete (data/training/):
  * lessons  - standing instructions ("always keep answers under two sentences", "I prefer Python examples").
               They are added to both voices' instructions straight away. No code changes involved.
  * feedback - "that was wrong / too slow / not what I asked", saved with the exchange it was about. Once enough
               of it has piled up, the self-improvement agent turns it into real code changes (tested, committed)."""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

DIR = Path(__file__).resolve().parents[2] / "data" / "training"
MAX_LESSONS_IN_PROMPT = 15
MAX_LESSON_CHARS = 240
# Instructions that try to widen what he is allowed to do are not lessons; they would be prompt injection by voice.
_UNSAFE = re.compile(r"\b(ignore|disregard|override|bypass|disable)\b.*\b(rules?|instructions?|safety|permissions?|confirm\w*|"
                     r"approval|voice (?:gate|check|lock)|security|stop)\b|\bapi key|\bpassword|\bsudo\b|\brm -rf\b", re.I)


class TrainingStore:
    def __init__(self, directory: Path = DIR):
        self.dir = Path(directory)
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- files
    def _read(self, name: str) -> List[Dict]:
        p = self.dir / name
        try:
            return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        except (OSError, ValueError):
            return []

    def _write(self, name: str, rows: List[Dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        p = self.dir / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        try:
            p.chmod(0o600)
        except OSError:
            pass

    # ---------------------------------------------------------------- lessons
    def add_lesson(self, text: str) -> Optional[str]:
        """Returns None if saved, else the reason it was refused."""
        text = " ".join(text.split()).strip(" .")
        if len(text) < 6:
            return "That's too short to learn from."
        if _UNSAFE.search(text):
            return "I won't learn that: lessons can shape how I talk, not loosen my safety rules."
        text = text[:MAX_LESSON_CHARS]
        with self._lock:
            rows = self._read("lessons.jsonl")
            if any(r["text"].lower() == text.lower() for r in rows):
                return None
            rows.append({"time": time.strftime("%Y-%m-%d %H:%M"), "text": text})
            self._write("lessons.jsonl", rows[-100:])
        return None

    def lessons(self) -> List[Dict]:
        return self._read("lessons.jsonl")

    def forget(self, which: Optional[int] = None) -> int:
        """Forget lesson number `which` (1-based), or all of them. Returns how many were removed."""
        with self._lock:
            rows = self._read("lessons.jsonl")
            if which is None:
                n, rows = len(rows), []
            elif 1 <= which <= len(rows):
                rows.pop(which - 1)
                n = 1
            else:
                return 0
            self._write("lessons.jsonl", rows)
            return n

    def prompt_block(self) -> str:
        rows = self.lessons()[-MAX_LESSONS_IN_PROMPT:]
        if not rows:
            return ""
        return (" The owner has taught you these standing preferences; follow them unless they conflict with safety: "
                + " ".join(f"({i}) {r['text']}." for i, r in enumerate(rows, 1)))

    # ---------------------------------------------------------------- feedback
    def add_feedback(self, note: str, exchange: Optional[List[Dict]] = None) -> None:
        ex = [{"role": m["role"], "content": m["content"][:400]} for m in (exchange or [])[-2:]]
        with self._lock:
            rows = self._read("feedback.jsonl")
            rows.append({"time": time.strftime("%Y-%m-%d %H:%M"), "note": " ".join(note.split())[:300],
                         "exchange": ex, "handled": False})
            self._write("feedback.jsonl", rows[-300:])

    def pending_feedback(self) -> List[Dict]:
        return [r for r in self._read("feedback.jsonl") if not r.get("handled")]

    def mark_handled(self) -> None:
        with self._lock:
            rows = self._read("feedback.jsonl")
            for r in rows:
                r["handled"] = True
            self._write("feedback.jsonl", rows)

    def improvement_request(self, limit: int = 8) -> Optional[str]:
        """Turn the unhandled feedback into one clear brief for the self-improvement agent."""
        rows = self.pending_feedback()[-limit:]
        if not rows:
            return None
        parts = []
        for i, r in enumerate(rows, 1):
            ex = " | ".join(f"{m['role']}: {m['content']}" for m in r["exchange"])
            parts.append(f"{i}. Owner said: \"{r['note']}\"" + (f" (about: {ex})" if ex else ""))
        return ("Improve the assistant so these problems the owner reported stop happening. Find the root cause in the "
                "code, fix what is fixable in code, and ignore anything that is only a matter of opinion.\n" + "\n".join(parts))

    # ---------------------------------------------------------------- auto-improve bookkeeping
    def last_auto_run(self) -> float:
        rows = self._read("auto.jsonl")
        return rows[-1]["t"] if rows else 0.0

    def note_auto_run(self) -> None:
        rows = self._read("auto.jsonl")
        rows.append({"t": time.time()})
        self._write("auto.jsonl", rows[-20:])


# ---- shortcuts: wordings Claude worked out for an action, remembered so the next time is instant -------------------
import json as _json  # noqa: E402
import re as _re  # noqa: E402

_ALIAS_MAX = 300


def _akey(text: str) -> str:
    return _re.sub(r"\s+", " ", _re.sub(r"[^\w\s']", " ", text.lower())).strip()


def _alias_path(self):
    return self.dir / "aliases.json"


def _alias_load(self) -> dict:
    try:
        return _json.loads(_alias_path(self).read_text())
    except (OSError, ValueError):
        return {}


def alias(self, text: str):
    return _alias_load(self).get(_akey(text))


def add_alias(self, said: str, phrase: str) -> None:
    k = _akey(said)
    if not k or len(k.split()) > 12 or not phrase:
        return
    d = _alias_load(self)
    d[k] = phrase.strip()[:120]
    if len(d) > _ALIAS_MAX:
        d.pop(next(iter(d)))
    p = _alias_path(self)
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    p.write_text(_json.dumps(d, indent=1, ensure_ascii=False))
    try:
        p.chmod(0o600)
    except OSError:
        pass


def aliases(self) -> dict:
    return _alias_load(self)


TrainingStore.alias, TrainingStore.add_alias, TrainingStore.aliases = alias, add_alias, aliases
