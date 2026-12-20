"""Phase 2: a local, privacy-conscious record of what really happened, so weaknesses are found from evidence and not from feelings.

It listens to the event bus (nothing in the voice pipeline changes) and to the latency metrics, and keeps, in one SQLite file:
  events     what each utterance, action, warning and brain change was (text already redacted by the assistant, cut to 200 chars),
  latency    every timed stage (speech recognition, Claude's first words, first sound ...),
  resources  CPU and memory, at most once a minute.
Nothing leaves the Mac. Rows older than the retention period are deleted at start-up. No audio is stored here."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

RETENTION_DAYS = 30
RESOURCE_EVERY_S = 60.0
TARGET_FIRST_AUDIO = 1.5


class Telemetry:
    def __init__(self, path: Path, session: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = Path(path), clock
        self.session = session or time.strftime("%Y%m%d-%H%M%S", time.localtime(clock()))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript("""
                create table if not exists events (id integer primary key, ts real, session text, kind text, outcome text, persona text, detail text);
                create table if not exists latency (ts real, session text, stage text, seconds real);
                create table if not exists resources (ts real, session text, cpu real, mem real);
                create index if not exists ev_ts on events(ts); create index if not exists lat_ts on latency(stage, ts);
            """)
            self._db.commit()
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        self._last_res = -1e9
        self.prune()

    # -- writing -------------------------------------------------------------------------------------
    def prune(self, days: int = RETENTION_DAYS) -> None:
        cut = self.clock() - days * 86400
        with self._lock:
            for t in ("events", "latency", "resources"):
                self._db.execute(f"delete from {t} where ts < ?", (cut,))
            self._db.commit()

    def record_event(self, etype: str, outcome: str = "", persona: str = "", **detail) -> None:       # etype, so a detail field may itself be called "kind"
        for k, v in list(detail.items()):
            if isinstance(v, str):
                detail[k] = v[:200]
        with self._lock:
            self._db.execute("insert into events (ts, session, kind, outcome, persona, detail) values (?,?,?,?,?,?)",
                             (self.clock(), self.session, etype, outcome, persona or "", json.dumps(detail, ensure_ascii=False)))
            self._db.commit()

    def record_latency(self, stage: str, seconds: float) -> None:
        with self._lock:
            self._db.execute("insert into latency values (?,?,?,?)", (self.clock(), self.session, stage, float(seconds)))
            self._db.commit()

    def record_resources(self, cpu: float, mem: float) -> None:
        now = self.clock()
        if now - self._last_res < RESOURCE_EVERY_S:
            return
        self._last_res = now
        with self._lock:
            self._db.execute("insert into resources values (?,?,?,?)", (now, self.session, float(cpu), float(mem)))
            self._db.commit()

    # -- the event bus --------------------------------------------------------------------------------
    def on_event(self, ev: dict) -> None:
        """Subscribe this to the EventBus. Never raises: a telemetry problem must not touch a conversation."""
        try:
            t = ev.get("type")
            if t == "utterance":
                v = ev.get("value") or {}
                a = v.get("audio") or {}
                self.record_event("utterance", v.get("outcome", ""), text=v.get("text", ""), quality=v.get("quality", ""), dbfs=a.get("rms_dbfs"),
                                  conf=v.get("stt_conf"), stt_s=v.get("stt_seconds"), reason=v.get("reason", ""))
            elif t == "heard":
                self.record_event("heard", "accepted" if ev.get("accepted") else "ignored", ev.get("persona", ""), text=ev.get("text", ""),
                                  reason=ev.get("reason", ""), speaker=ev.get("speaker", ""), score=ev.get("score"), status=ev.get("status", ""),
                                  typed=bool(ev.get("typed")), quality=ev.get("quality", ""), woke=bool(ev.get("woke")))
            elif t == "action":
                res = str(ev.get("result", "")).split("\n", 1)[0]
                self.record_event("action", "failed" if looks_failed(res) else "ok", kind=ev.get("kind", ""), describe=ev.get("describe", ""), result=res)
            elif t == "note" and ev.get("level") == "warn":
                self.record_event("warning", "", text=ev.get("text", ""))
            elif t == "brain":
                v = ev.get("value") or {}
                self.record_event("brain", "ok" if v.get("ok", True) else "degraded", detail=v.get("detail", ""))
            elif t == "hold":
                self.record_event("hold", ev.get("outcome", ""), window=ev.get("window"))
            elif t == "reply":
                self.record_event("reply", "", ev.get("persona", ""), text=ev.get("text", ""))
            elif t == "note" and str(ev.get("text", "")).startswith("Interrupted"):
                self.record_event("interrupt", "", text=ev.get("text", ""))
            elif t == "system":
                self.record_resources(float(ev.get("cpu", 0)), float(ev.get("mem", 0)))
        except Exception:                                            # noqa: BLE001
            pass

    def record_signal(self, kind: str, what: str) -> None:
        """Errors and recoveries from the Metrics object (the voice pipeline's own failure counters)."""
        self.record_event(kind, "", what=what)

    def attach(self, bus) -> Callable[[], None]:
        return bus.subscribe(self.on_event)

    def import_history(self, history_file: Path) -> int:
        """One-time import of the console's saved transcript (data/history.jsonl) so the first reports use real earlier sessions.
        It is idempotent: a marker row records that it was done. Only fields the live path records are taken; text is already redacted."""
        if self.count("meta", "history_imported"):
            return 0
        n = 0
        try:
            lines = Path(history_file).read_text().splitlines()
        except OSError:
            return 0
        saved_clock, saved_session = self.clock, self.session
        try:
            self.session = "history"
            for ln in lines:
                try:
                    ev = json.loads(ln)
                except ValueError:
                    continue
                ts = float(ev.get("ts") or 0)
                if ts <= 0 or ev.get("type") not in ("heard", "action", "note", "reply"):
                    continue
                self.clock = lambda ts=ts: ts                          # keep the real time of each old event
                self.on_event(ev)
                n += 1
        finally:
            self.clock, self.session = saved_clock, saved_session
        self.record_event("meta", "history_imported", imported=n)
        return n

    # -- reading ------------------------------------------------------------------------------------------
    def events(self, kind: str, since: float = 0.0, limit: int = 5000) -> List[dict]:
        with self._lock:
            rows = self._db.execute("select id, ts, session, outcome, persona, detail from events where kind=? and ts>=? order by ts desc limit ?",
                                    (kind, since, limit)).fetchall()
        return [{"id": r[0], "ts": r[1], "session": r[2], "outcome": r[3], "persona": r[4], **json.loads(r[5] or "{}")} for r in rows]

    def addressed_lines(self, since: float = 0.0) -> List[dict]:
        """Lines that actually reached the assistant (accepted, spoken). Background chatter and TV are heard too, but they say nothing about
        how well the assistant hears YOU, so they are never counted in a quality rate."""
        return [e for e in self.events("heard", since) if e["outcome"] == "accepted" and not e.get("typed")]

    def count(self, kind: str, outcome: Optional[str] = None, since: float = 0.0) -> int:
        q, args = "select count(*) from events where kind=? and ts>=?", [kind, since]
        if outcome is not None:
            q += " and outcome=?"
            args.append(outcome)
        with self._lock:
            return int(self._db.execute(q, args).fetchone()[0])

    def latency_values(self, stage: str, since: float = 0.0) -> List[float]:
        with self._lock:
            return [r[0] for r in self._db.execute("select seconds from latency where stage=? and ts>=? order by ts", (stage, since))]

    def latency(self, stage: str, since: float = 0.0) -> Optional[Dict[str, float]]:
        vals = self.latency_values(stage, since)
        if not vals:
            return None
        import numpy as np                                            # the same linear-interpolation percentiles the live metrics use, so the numbers agree
        p50, p95, p99 = (round(float(np.percentile(vals, q)), 2) for q in (50, 95, 99))
        return {"n": len(vals), "p50": p50, "p95": p95, "p99": p99}

    def within_target(self, since: float = 0.0, target: float = TARGET_FIRST_AUDIO) -> Optional[float]:
        vals = self.latency_values("first_audio", since)
        return round(sum(v <= target for v in vals) / len(vals), 2) if vals else None

    def resources(self, since: float = 0.0) -> List[Dict[str, float]]:
        with self._lock:
            return [{"ts": r[0], "cpu": r[1], "mem": r[2]} for r in self._db.execute("select ts, cpu, mem from resources where ts>=? order by ts", (since,))]

    def close(self) -> None:
        with self._lock:
            self._db.close()


FAIL_MARKERS = ("that failed", "i couldn't", "i could not", "couldn't find", "didn't close", "took too long", "i don't know how", "can't do that",
                "no application", "not found", "unsafe", "isn't set up")


def looks_failed(result: str) -> bool:
    low = (result or "").lower()
    return any(m in low for m in FAIL_MARKERS)
