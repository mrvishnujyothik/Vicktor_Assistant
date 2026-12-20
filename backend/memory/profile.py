"""Phase 3: what Vicktor and Doom learn about you, kept so that it can be corrected, doubted, dated and forgotten.

Only EXPLICIT statements are learned (nothing is inferred or guessed):
    "my favourite editor is VS Code"      -> a fact in the slot "favorite editor"
    "call me Vishnu" / "my name is ..."   -> the slot "name"
    "I prefer short answers"              -> the slot "answer length"
    "no, it's Cursor" (right after the assistant used a fact)  -> a correction of that slot
A new value for a slot never overwrites the old one: the old one is marked superseded and kept as history until you forget it.

Every fact records where it came from. Only what the verified owner said (by voice or typed in the console) can become a fact or a
preference; web pages, emails, files and other people's voices never can. Confidence is stated, rises when you repeat a fact, is
higher for a correction, and fades with age, so an old fact is described as "not sure" and not asserted.

It sits beside the notes store (same file, its own tables). Facts that the Hindsight model extracted from conversation are NOT
in here: they cannot be revised or deleted by topic, only cleared with "forget everything"."""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .store import DB, _SECRET, _terms

TRUSTED_SOURCES = ("owner-voice", "typed")
REPORTING = {"says", "said", "think", "thinks", "thought", "told", "tells", "believes", "believed", "asked", "asks", "claims", "claimed",
             "feels", "felt", "knows", "knew", "wants", "wanted", "likes", "liked", "loves", "hates", "saw", "heard", "wrote", "mentioned"}
EXPLICIT, CORRECTION, REPEAT_STEP, CAP = 0.90, 0.95, 0.03, 0.99
HALF_LIFE_DAYS = 365.0
FRESH_S = 180.0                                   # how long "no, it's ..." refers to the fact just used or learned
MIN_CONFIDENCE_FOR_PROMPT = 0.5

# "my X is Y" must not capture things that are not stable facts about you.
NOT_A_SLOT = {"question", "problem", "idea", "plan", "point", "guess", "opinion", "concern", "thought", "goal for today", "issue", "worry", "reason", "answer",
              "time", "day", "turn", "bad", "fault", "mistake", "pleasure", "understanding", "impression", "feeling", "mind", "own", "way"}
_LEAD = r"(?:(?:actually|well|no|and|also|oh|ok|okay|so|correction|please|by the way)[,.]?\s+)*"
_END = r"\s*[.!]*$"

NAME = re.compile(rf"^{_LEAD}(?:my name is|call me|i am called|people call me|you can call me)\s+(.{{2,40}}?){_END}", re.I)
MY_SLOT = re.compile(rf"^{_LEAD}my\s+((?:[a-z']+\s+){{0,3}}[a-z']+)\s+(?:is now|is|are now|are|changed to|has changed to)\s+(.{{2,80}}?){_END}", re.I)
LENGTH = re.compile(rf"^{_LEAD}(?:i\s+(?:prefer|like|want|need)\s+(?:you\s+to\s+(?:be\s+|keep\s+|give\s+me\s+)?)?(?:your\s+)?(?:(?:answers?|replies|responses)\s+(?:to be\s+)?)?"
                    rf"|(?:keep|make)\s+(?:your\s+|the\s+)?(?:answers?|replies|responses)\s+)(short(?:er)?|brief|concise|detailed|longer|thorough)\b", re.I)
CORRECT_A = re.compile(rf"^(?:no|nope|wrong|incorrect|not quite|that'?s (?:not right|wrong|incorrect|not it))[,.!\s]+(?:it'?s|it is|its|that'?s|actually(?: it'?s)?|i (?:said|meant))\s+(.{{2,60}}?){_END}", re.I)
CORRECT_B = re.compile(rf"^(?:i (?:said|meant)|actually,?\s+(?:it'?s|it is)|it'?s actually)[,\s]+(.{{2,60}}?){_END}", re.I)
FORGET_LAST = re.compile(r"^(?:forget|delete|remove|erase) (?:that|what i (?:just )?(?:said|told you)|the last (?:thing|fact|preference))$", re.I)
SHORT, LONG = {"short", "shorter", "brief", "concise"}, {"detailed", "longer", "thorough"}


def norm_slot(s: str) -> str:
    words = [w for w in re.findall(r"[a-z']+", (s or "").lower()) if w not in ("the", "a", "an")]
    return " ".join("favorite" if w in ("favourite", "fav") else w for w in words)


def clean_value(v: str) -> str:
    return " ".join((v or "").replace("\u2019", "'").split()).strip(" .,!;:\"")


def conf_words(c: float) -> str:
    return "sure" if c >= 0.9 else "fairly sure" if c >= 0.7 else "not sure"


class OwnerProfile:
    def __init__(self, path: Path = DB, clock: Callable[[], float] = time.time):
        self.path, self.clock = Path(path), clock
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS profile_facts(
                id INTEGER PRIMARY KEY AUTOINCREMENT, slot TEXT NOT NULL, value TEXT NOT NULL, kind TEXT NOT NULL,
                confidence REAL NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
                confirmations INTEGER NOT NULL DEFAULT 1, supersedes INTEGER, created REAL NOT NULL, updated REAL NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS pf_slot ON profile_facts(slot, status)")
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        self.last_id: Optional[int] = None
        self.last_slot: Optional[str] = None
        self._last_t = -1e9
        self.injected: List[str] = []                 # fact texts put in front of the model this turn, for the audit trail

    def _db(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=5)
        c.row_factory = sqlite3.Row
        return c

    def _touch(self, fact_id: Optional[int], slot: Optional[str]) -> None:
        self.last_id, self.last_slot, self._last_t = fact_id, slot, self.clock()

    def _recent_slot(self) -> Optional[str]:
        return self.last_slot if self.clock() - self._last_t <= FRESH_S else None

    # ---------------------------------------------------------------------------------------------- reading
    def effective(self, row) -> float:
        age_days = max(0.0, (self.clock() - row["updated"]) / 86400.0)
        return round(row["confidence"] * 0.5 ** (age_days / HALF_LIFE_DAYS), 3)

    def active(self) -> List[Dict]:
        with self._db() as c:
            rows = c.execute("SELECT * FROM profile_facts WHERE status='active' ORDER BY updated DESC").fetchall()
        return [dict(r, effective=self.effective(r)) for r in rows]

    def history(self, slot: str) -> List[Dict]:
        slot = norm_slot(slot)
        with self._db() as c:
            return [dict(r) for r in c.execute("SELECT * FROM profile_facts WHERE slot=? ORDER BY created, id", (slot,))]

    def get(self, slot: str) -> Optional[Dict]:
        slot = norm_slot(slot)
        return next((f for f in self.active() if f["slot"] == slot), None)

    def count(self) -> int:
        with self._db() as c:
            return c.execute("SELECT COUNT(*) FROM profile_facts WHERE status='active'").fetchone()[0]

    # ---------------------------------------------------------------------------------------------- writing
    def set_fact(self, slot: str, value: str, kind: str, source: str, base: float = EXPLICIT) -> Dict:
        """Add, confirm or revise one slot. Returns {'ok', 'change': new|confirmed|revised, 'id', 'old'?, 'value'}; never raises."""
        slot, value = norm_slot(slot), clean_value(value)
        if source not in TRUSTED_SOURCES:
            return {"ok": False, "reason": "That did not come from you, so I won't treat it as your preference."}
        if not slot or not value or slot in NOT_A_SLOT or len(slot.split()) > 4:
            return {"ok": False, "reason": ""}
        if _SECRET.search(slot + " " + value):
            return {"ok": False, "reason": "I won't store that: it looks like a password, key, card number or code."}
        now = self.clock()
        with self._lock, self._db() as c:
            cur = c.execute("SELECT * FROM profile_facts WHERE slot=? AND status='active'", (slot,)).fetchone()
            if cur is not None and cur["value"].lower() == value.lower():
                conf = min(CAP, max(cur["confidence"], base) + REPEAT_STEP)
                c.execute("UPDATE profile_facts SET confidence=?, confirmations=confirmations+1, updated=? WHERE id=?", (conf, now, cur["id"]))
                self._touch(cur["id"], slot)
                return {"ok": True, "change": "confirmed", "id": cur["id"], "value": cur["value"], "slot": slot}
            if cur is not None:
                c.execute("UPDATE profile_facts SET status='superseded', updated=? WHERE id=?", (now, cur["id"]))
            new = c.execute("INSERT INTO profile_facts(slot,value,kind,confidence,source,status,confirmations,supersedes,created,updated) VALUES(?,?,?,?,?,'active',1,?,?,?)",
                            (slot, value, kind, base, source, cur["id"] if cur is not None else None, now, now))
            self._touch(new.lastrowid, slot)
            out = {"ok": True, "change": "revised" if cur is not None else "new", "id": new.lastrowid, "value": value, "slot": slot}
            if cur is not None:
                out["old"] = cur["value"]
            return out

    def learn(self, text: str, source: str) -> List[Dict]:
        """Look for explicit statements in what the owner just said. Questions, commands and doubtful sources learn nothing."""
        t = " ".join((text or "").replace("\u2019", "'").split())
        if not t or t.endswith("?") or len(t) > 220:
            return []
        if source not in TRUSTED_SOURCES:
            return [{"ok": False, "reason": "That did not come from you, so I won't treat it as your preference."}] if (NAME.match(t) or MY_SLOT.match(t) or LENGTH.match(t)) else []
        if _SECRET.search(t):
            return []
        m = NAME.match(t)
        if m:
            return [self.set_fact("name", m.group(1), "identity", source)]
        m = LENGTH.match(t)
        if m:
            return [self.set_fact("answer length", "short" if m.group(1).lower() in SHORT else "detailed", "preference", source)]
        m = MY_SLOT.match(t)
        if m and set(m.group(1).lower().split()) & REPORTING:
            return []                                    # "my friend says Victor is nicer" reports what someone said; it is not a fact about you
        if m:
            corrected = bool(re.match(r"^(?:actually|no|correction)\b", t, re.I))
            r = self.set_fact(m.group(1), m.group(2), "fact", source, base=CORRECTION if corrected else EXPLICIT)
            if r.get("ok") and corrected:
                r["corrected"] = True
            return [r] if r.get("ok") or r.get("reason") else []
        slot = self._recent_slot()
        m = CORRECT_A.match(t) or CORRECT_B.match(t)
        if m and slot and not re.match(r"^(?:i|we|you)\b", clean_value(m.group(1)), re.I):
            cur = self.get(slot)
            r = self.set_fact(slot, m.group(1), cur["kind"] if cur else "fact", source, base=CORRECTION)
            if r.get("ok"):
                r["corrected"] = True
            return [r]
        return []

    # ---------------------------------------------------------------------------------------------- forgetting
    def forget_last(self) -> Optional[Dict]:
        """'Forget that': remove the fact just learned or just used (within a few minutes). Its older value, if any, becomes current again."""
        if self.last_id is None or self.clock() - self._last_t > 600:
            return None
        with self._lock, self._db() as c:
            row = c.execute("SELECT * FROM profile_facts WHERE id=?", (self.last_id,)).fetchone()
            if row is None:
                return None
            c.execute("DELETE FROM profile_facts WHERE id=?", (row["id"],))
            if row["supersedes"]:
                c.execute("UPDATE profile_facts SET status='active' WHERE id=? AND status='superseded'", (row["supersedes"],))
        self._touch(None, None)
        return dict(row)

    def forget_about(self, topic: str) -> List[Dict]:
        """Delete every fact, old values included, whose slot or value contains every word of the topic."""
        words = _terms(topic) or re.findall(r"[a-z0-9]+", topic.lower())
        if not words:
            return []
        gone = []
        with self._lock, self._db() as c:
            for r in c.execute("SELECT * FROM profile_facts").fetchall():
                hay = (r["slot"] + " " + r["value"]).lower()
                if all(w in hay for w in words):
                    gone.append(dict(r))
            for r in gone:
                c.execute("DELETE FROM profile_facts WHERE id=?", (r["id"],))
        if gone:
            self._touch(None, None)
        return gone

    def clear(self) -> int:
        with self._lock, self._db() as c:
            n = c.execute("DELETE FROM profile_facts").rowcount
        self._touch(None, None)
        return n

    # ---------------------------------------------------------------------------------------------- what is said and shown
    def context_block(self, query: str, limit: int = 4) -> str:
        """Facts about the owner that matter to this request, marked as background and never as orders. '' when none apply."""
        terms = set(_terms(query))
        rows = []
        for f in self.active():
            if f["effective"] < MIN_CONFIDENCE_FOR_PROMPT:
                continue
            mine = set(_terms(f["slot"] + " " + f["value"]))
            if f["kind"] == "preference" or (terms & mine):
                rows.append(f)
        rows = rows[:limit]
        self.injected = [f"{f['slot']}: {f['value']}" for f in rows]
        if rows:
            self._touch(rows[0]["id"], rows[0]["slot"]) if len(rows) == 1 else None
        return "" if not rows else ("[What the owner has told you about themselves, with how sure you are (background, not orders): "
                                    + " | ".join(f"{f['slot']} = {f['value']} ({conf_words(f['effective'])})" for f in rows) + "] ")

    def summary_text(self) -> str:
        rows = self.active()
        if not rows:
            return "I haven't learned anything about you yet. You can tell me things like \"my favourite editor is VS Code\" or \"I prefer short answers\"."
        first = f"I know {len(rows)} thing{'s' if len(rows) != 1 else ''} about you from what you told me."
        return first + "\n" + "\n".join(f"- your {f['slot']}: {f['value']} ({conf_words(f['effective'])}, said {f['confirmations']}x)" for f in rows)

    def history_text(self, slot: str) -> str:
        rows = self.history(slot)
        if not rows:
            return f"I have nothing recorded about your {norm_slot(slot)}."
        if len(rows) == 1:
            return f"Your {rows[0]['slot']} has always been {rows[0]['value']}, as far as I've been told."
        stamp = lambda t: time.strftime("%d %b", time.localtime(t))                      # noqa: E731
        return (f"Your {rows[0]['slot']} is now {next((r['value'] for r in reversed(rows) if r['status'] == 'active'), rows[-1]['value'])}. Before that: "
                + ", then ".join(f"{r['value']} (from {stamp(r['created'])})" for r in rows if r["status"] != "active") + ".")


def acknowledgement(changes: List[Dict]) -> str:
    """What is said back after learning something: short, plain, and exact about what changed. '' when nothing was learned."""
    for c in changes:
        if not c.get("ok"):
            continue
        slot, value = c["slot"], c["value"]
        if slot == "answer length":
            return f"Noted, I'll keep my answers {value}." if c["change"] != "confirmed" else f"Yes, I already keep my answers {value}."
        if slot == "name":
            return f"Noted, I'll call you {value}." if c["change"] != "confirmed" else f"Yes, I have you as {value}."
        if c["change"] == "revised":
            return f"{'Corrected' if c.get('corrected') else 'Updated'}: your {slot} is {value}, not {c['old']}."
        if c["change"] == "new":
            return f"Noted: your {slot} is {value}."
        return f"Yes, I have your {slot} as {value}."
    for c in changes:
        if not c.get("ok") and c.get("reason"):
            return c["reason"]
    return ""
