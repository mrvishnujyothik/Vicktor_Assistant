"""Phase 10: idle-time work with hard gates, a daily digest, and the real-data snapshot the dashboard shows.

Nothing runs unless EVERY gate is open: kill switch off, not in safe mode, policy verified, inside working hours,
idle long enough, CPU under the limit, and no other development task running. Jobs are sequential (one at a time) and
each has a minimum interval. The gates are re-checked before every job, so stopping takes effect between jobs at the latest.
A job that has nothing to report returns "" and leaves no trace; a job that did something is written to the evolution log."""
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

TICK_S = 60.0


@dataclass
class Job:
    name: str
    fn: Callable[[], str]
    every_s: float
    allowed: Callable[[], Tuple[bool, str]] = field(default=lambda: (True, ""))


class Scheduler:
    def __init__(self, settings, kill, safe: Callable[[], bool], policy_ok: Callable[[], Tuple[bool, str]], jobs: List[Job], evolution,
                 state_path: Path, digest_dir: Path, busy: Callable[[], bool] = lambda: False,
                 views: Optional[Dict[str, Callable[[], object]]] = None, clock: Callable[[], float] = time.time):
        self.settings, self.kill, self.safe, self.policy_ok = settings, kill, safe, policy_ok
        self.jobs, self.evolution, self.busy = jobs, evolution, busy
        self.state_path, self.digest_dir = Path(state_path), Path(digest_dir)
        self.views, self.clock = views or {}, clock
        self.last_active = clock()                 # a fresh start is not idle until idle_minutes have passed
        self.cpu = 0.0
        self.last_gate = ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ what the assistant is doing right now
    def on_event(self, ev: dict) -> None:
        """Subscribe to the event bus. Only real conversation counts as activity, not room noise."""
        t = ev.get("type")
        if (t == "heard" and (ev.get("accepted") or ev.get("typed"))) or t in ("reply", "action"):
            self.last_active = self.clock()
        elif t == "system":
            try:
                self.cpu = float(ev.get("cpu", 0.0)) / 100.0
            except (TypeError, ValueError):
                pass

    def touch(self) -> None:
        self.last_active = self.clock()

    # ------------------------------------------------------------------ gates
    def gates(self) -> Tuple[bool, str]:
        if self.kill.is_on():
            return False, "the kill switch is on"
        if self.safe():
            return False, "safe mode after repeated failed starts"
        ok, why = self.policy_ok()
        if not ok:
            return False, why or "the policy is not verified"
        if not self.settings.in_hours(self.clock()):
            return False, f"outside working hours ({self.settings.get('hours')})"
        idle = self.clock() - self.last_active
        need = float(self.settings.get("idle_minutes")) * 60
        if idle < need:
            return False, f"you were active {int(idle)} s ago; I wait for {int(need)} s of quiet"
        if self.cpu > float(self.settings.get("cpu_limit")):
            return False, f"the machine is busy (CPU {self.cpu:.0%} over the {float(self.settings.get('cpu_limit')):.0%} limit)"
        if self.busy():
            return False, "another development task is running"
        return True, ""

    # ------------------------------------------------------------------ state
    def _state(self) -> Dict:
        try:
            return json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return {"last_run": {}, "last_result": {}}

    def _save(self, s: Dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(s, indent=1))

    # ------------------------------------------------------------------ running
    def tick(self) -> List[str]:
        ok, why = self.gates()
        self.last_gate = why
        done: List[str] = []
        if not ok:
            return done
        s = self._state()
        for job in self.jobs:
            if self.clock() - s["last_run"].get(job.name, 0.0) < job.every_s:
                continue
            allowed, reason = job.allowed()
            if not allowed:
                continue
            ok, why = self.gates()                         # re-check before every job: a stop lands between jobs at the latest
            if not ok:
                self.last_gate = why
                break
            try:
                result = (job.fn() or "").strip()
            except Exception as e:                         # a job must never take the scheduler down
                result = f"failed: {type(e).__name__}"
            s["last_run"][job.name] = self.clock()
            if result:
                s["last_result"][job.name] = {"at": self.clock(), "text": result[:240]}
                self.evolution.add("schedule", f"ran {job.name} while idle", job=job.name, result=result[:240])
                done.append(f"{job.name}: {result[:120]}")
            self._save(s)
        return done

    def start(self, period: float = TICK_S) -> None:
        if self._thread and self._thread.is_alive():
            return

        def loop():
            while not self._stop.wait(period):
                try:
                    self.tick()
                except Exception:
                    pass
        self._stop.clear()
        self._thread = threading.Thread(target=loop, daemon=True, name="daie-scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ reporting (real data only)
    def digest(self, hours: float = 24.0) -> str:
        cutoff = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.clock() - hours * 3600))
        rows = [r for r in self.evolution.all() if r.get("time", "") >= cutoff]
        if not rows:
            return f"In the last {int(hours)} hours I recorded nothing: no plans, development, deployments or adjustments."
        lines = [f"In the last {int(hours)} hours I recorded {len(rows)} event(s):"]
        lines += [f"- {r['time']} {r['kind']}: {r['title']}" for r in rows[-25:]]
        return "\n".join(lines)

    def away_summary(self) -> str:
        since = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.last_active))
        rows = [r for r in self.evolution.all() if r.get("time", "") >= since and r.get("kind") != "note"]
        if not rows:
            return "I did nothing on my own since you were last here. I only work when every gate is open, and I record everything I do."
        return f"Since you were last here I recorded {len(rows)} thing(s): " + "; ".join(f"{r['kind']}: {r['title']}" for r in rows[-6:]) + "."

    def write_digest(self) -> Path:
        self.digest_dir.mkdir(parents=True, exist_ok=True)
        p = self.digest_dir / (time.strftime("%Y-%m-%d", time.localtime(self.clock())) + ".md")
        p.write_text("# Daily digest\n\n" + self.digest() + "\n")
        return p

    def status_text(self) -> str:
        ok, why = self.gates()
        level = self.settings.get("level")
        s = self._state()
        ran = ", ".join(f"{k} ({time.strftime('%H:%M', time.localtime(v['at']))})" for k, v in s.get("last_result", {}).items()) or "nothing yet"
        state = "I am allowed to work while you are idle." if ok else f"I am not working now: {why.rstrip('.')}."
        return f"Autonomy level {level}. {state} Recent idle work: {ran}."

    def snapshot(self) -> Dict:
        ok, why = self.gates()
        s = self._state()
        out: Dict = {"level": self.settings.get("level"), "settings": self.settings.all(),
                     "kill": {"on": self.kill.is_on(), "reason": self.kill.reason() if self.kill.is_on() else ""},
                     "safe_mode": bool(self.safe()), "working": ok, "why_not": why,
                     "idle_s": int(self.clock() - self.last_active), "cpu": round(self.cpu, 2),
                     "jobs": [{"name": j.name, "every_s": j.every_s, "last_run": s["last_run"].get(j.name),
                               "last_result": (s["last_result"].get(j.name) or {}).get("text", "")} for j in self.jobs],
                     "evolution": self.evolution.recent(12) if hasattr(self.evolution, "recent") else []}
        for name, fn in self.views.items():
            try:
                out[name] = fn()
            except Exception:                              # one broken view must not hide the others
                out[name] = None
        return out
