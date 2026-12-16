"""Shared long-term memory for Vicktor and Doom: one SQLite file both of them read and write.

Only what you ask to be remembered is stored (ideas, decisions, facts, project notes). Secrets (passwords, API keys, private
keys, card numbers) are refused. You can search, correct and delete anything. Retrieval is keyword-scored: no vector database
until semantic search genuinely becomes necessary."""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

DB = Path(__file__).resolve().parents[2] / "data" / "memory.db"
KINDS = ("note", "idea", "decision", "fact", "project", "task", "problem")
# Token shapes also come from OpenJarvis's credential stripper (Apache-2.0): GitHub gho_, Slack xoxb-, Bearer tokens.
_TOKENS = re.compile(r"(sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[po]_[A-Za-z0-9]{36}|xox[bp]-[0-9A-Za-z-]+|Bearer\s+[A-Za-z0-9_.-]{20,})")
_SECRET = re.compile(
    r"(sk-[a-z0-9_-]{8,}|gh[po]_[a-z0-9]{16,}|xox[bp]-[0-9a-z-]{8,}|bearer\s+[a-z0-9_.-]{20,}|AKIA[0-9A-Z]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY|\bpassword\b|\bpasscode\b|\bpin\b\s*(is|:)|"
    r"\b(?:api|secret|access)[ _-]?(?:key|token)\b|\bcvv\b|\b(?:\d[ -]?){13,19}\b|\botp\b|\bone[- ]time (?:code|password)\b)", re.I)
_STOP = set("a an the of to for and or in on at is are was were be it this that with my your our i you we do does did how what when where "
            "why who which about me remember recall tell please can could would should have has had not no yes".split())


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", " ".join(text.lower().split()))


def _terms(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1]


class MemoryStore:
    def __init__(self, path: Path = DB):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS memories(
                id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, text TEXT NOT NULL, norm TEXT NOT NULL UNIQUE,
                project TEXT, source TEXT, created REAL NOT NULL, updated REAL NOT NULL)""")
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _db(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=5)
        c.row_factory = sqlite3.Row
        return c

    # ------------------------------------------------------------------ write
    def add(self, text: str, kind: str = "note", project: Optional[str] = None, source: str = "voice") -> Dict:
        """Returns {'ok': bool, 'id': int?, 'duplicate': bool?, 'reason': str?}."""
        text = " ".join(text.split()).strip(" .")
        if len(text) < 4:
            return {"ok": False, "reason": "That's too short to remember."}
        if _SECRET.search(text):
            return {"ok": False, "reason": "I won't store that: it looks like a password, key, card number or code. Keep those in a password manager."}
        kind = kind if kind in KINDS else "note"
        text = text[:600]
        now, norm = time.time(), _norm(text)
        with self._lock, self._db() as c:
            row = c.execute("SELECT id FROM memories WHERE norm=?", (norm,)).fetchone()
            if row:
                c.execute("UPDATE memories SET updated=? WHERE id=?", (now, row["id"]))
                return {"ok": True, "id": row["id"], "duplicate": True}
            cur = c.execute("INSERT INTO memories(kind,text,norm,project,source,created,updated) VALUES(?,?,?,?,?,?,?)",
                            (kind, text, norm, project, source, now, now))
            return {"ok": True, "id": cur.lastrowid, "duplicate": False}

    def update(self, mem_id: int, text: str) -> Dict:
        text = " ".join(text.split()).strip(" .")
        if _SECRET.search(text):
            return {"ok": False, "reason": "I won't store that."}
        with self._lock, self._db() as c:
            if not c.execute("SELECT 1 FROM memories WHERE id=?", (mem_id,)).fetchone():
                return {"ok": False, "reason": "There's no memory with that number."}
            c.execute("UPDATE memories SET text=?, norm=?, updated=? WHERE id=?", (text[:600], _norm(text), time.time(), mem_id))
            return {"ok": True, "id": mem_id}

    def delete(self, mem_id: Optional[int] = None) -> int:
        """Delete one memory, or all of them when mem_id is None. Returns how many were removed."""
        with self._lock, self._db() as c:
            if mem_id is None:
                return c.execute("DELETE FROM memories").rowcount
            return c.execute("DELETE FROM memories WHERE id=?", (mem_id,)).rowcount

    # ------------------------------------------------------------------ read
    def all(self, limit: int = 200) -> List[Dict]:
        with self._db() as c:
            return [dict(r) for r in c.execute("SELECT * FROM memories ORDER BY updated DESC LIMIT ?", (limit,))]

    def count(self) -> int:
        with self._db() as c:
            return c.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def search(self, query: str, limit: int = 5, project: Optional[str] = None) -> List[Dict]:
        terms = _terms(query)
        if not terms:
            return []
        scored = []
        now = time.time()
        for r in self.all(500):
            if project and r["project"] and r["project"] != project:
                continue
            hay = _terms(r["text"] + " " + (r["project"] or "") + " " + r["kind"])
            hits = sum(1 for t in terms if any(h == t or h.startswith(t) or (len(h) > 3 and t.startswith(h)) or (len(t) > 2 and t in h) for h in hay))
            if hits:
                recency = 1.0 / (1.0 + (now - r["updated"]) / 86400.0 / 30.0)       # gentle preference for newer memories
                scored.append((hits / len(terms) + 0.15 * recency, r))
        scored.sort(key=lambda x: -x[0])
        return [r for _, r in scored[:limit]]

    def context_block(self, query: str, limit: int = 4) -> str:
        """Relevant memories formatted for the model; '' when nothing matches (so nothing is added to the prompt)."""
        rows = self.search(query, limit)
        if not rows:
            return ""
        return "[Memory you were asked to keep, shared by both assistants: " + " | ".join(
            f"#{r['id']} ({r['kind']}) {r['text']}" for r in rows) + "] "


def strip_credentials(text: str) -> str:
    """Remove token-shaped strings but keep the rest of the sentence (used on what is sent to Claude)."""
    return _TOKENS.sub("[removed: looks like a key]", text or "")


def redact(text: str) -> str:
    """For transcripts and logs: never write something that looks like a password / key / card number to disk or screen."""
    return "[redacted: sounds like a secret]" if _SECRET.search(text or "") else text
