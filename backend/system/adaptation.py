"""Phase 9: bounded, evidence-backed, reversible adjustment of one setting.

Only `merge_window_s` is adjustable: it is the single setting that has a real hook in the assistant AND measurable evidence
(held sentences that were flushed too early, and the delay cost of waiting). Everything else is out of reach on purpose:
the speaker threshold, wake rules, limits, policy and approval are never touched here.
A change is small (one step), inside hard bounds, written to the evolution log with its evidence, undoable, and reviewed
after enough new data: if it made things worse it is reverted automatically."""
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

TUNABLES = {"merge_window_s": {"lo": 0.5, "hi": 3.0, "step": 0.3, "default": 1.0}}      # "default" is only a fallback: boot passes the config value
FORBIDDEN_WORDS = ("speaker", "threshold", "wake", "policy", "kill", "approval", "audit", "limit", "level", "auto_", "token", "key")
LATE_S = 4.0          # a continuation this soon after an early answer means the window was too short
MIN_HOLDS = 10        # evidence needed before proposing anything
REVIEW_HOLDS = 10     # new evidence needed before judging a change
DAY = 86400.0


@dataclass
class Proposal:
    key: str
    old: float
    new: float
    why: str
    evidence: Dict

    def text(self) -> str:
        return f"Change {self.key} from {self.old} to {self.new}. {self.why}"


class Adapter:
    def __init__(self, telemetry, settings, evolution, path: Path, clock: Callable[[], float] = time.time,
                 defaults: Optional[Dict[str, float]] = None):
        self.t, self.settings, self.evolution, self.path, self.clock = telemetry, settings, evolution, Path(path), clock
        self.defaults = defaults or {}                  # the values in the config file, so "back to default" means what you wrote there
        self.live: Optional[Callable[[str, float], None]] = None      # the running assistant, so a change takes effect now

    # ------------------------------------------------------------------ state
    def _state(self) -> Dict:
        try:
            s = json.loads(self.path.read_text())
        except (OSError, ValueError):
            s = {}
        s.setdefault("overlay", {})
        s.setdefault("history", [])
        return s

    def _save(self, s: Dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(s, indent=1))
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def history(self) -> List[Dict]:
        return self._state()["history"][-10:]

    def overlay(self) -> Dict[str, float]:
        """What start-up applies on top of the config file. Safe mode ignores it."""
        return {k: v for k, v in self._state()["overlay"].items() if k in TUNABLES}

    def current(self, key: str) -> float:
        return float(self.overlay().get(key, self._default(key)))

    def _default(self, key: str) -> float:
        return float(self.defaults.get(key, TUNABLES[key]["default"]))

    # ------------------------------------------------------------------ evidence
    def evidence(self, since: float = 0.0, until: float = 1e18) -> Dict:
        holds = [e for e in self.t.events("hold", since) if e["ts"] <= until]
        flushed = sorted((e["ts"] for e in holds if e["outcome"] == "flushed"))
        merged = sum(1 for e in holds if e["outcome"] == "merged")
        heard = sorted(e["ts"] for e in self.t.addressed_lines(since) if not e.get("woke"))
        late = sum(1 for f in flushed if any(f < h <= f + LATE_S for h in heard))
        return {"flushed": len(flushed), "merged": merged, "late": late,
                "late_rate": round(late / len(flushed), 3) if flushed else 0.0}

    def _first_sound_p50(self, since: float) -> Optional[float]:
        v = self.t.latency_values("first_audio", since)
        return round(statistics.median(v), 2) if len(v) >= 5 else None

    def _since_last_change(self) -> float:
        h = self._state()["history"]
        return max([max(e["at"], e.get("reverted_at", 0.0)) for e in h] or [0.0])      # any change, including an undo, restarts the evidence

    # ------------------------------------------------------------------ proposing
    def propose(self) -> Optional[Proposal]:
        ev = self.evidence(self._since_last_change())
        if ev["flushed"] < MIN_HOLDS:
            return None
        key, spec = "merge_window_s", TUNABLES["merge_window_s"]
        cur = self.current(key)
        if ev["late_rate"] >= 0.25 and cur < spec["hi"]:
            new = round(min(spec["hi"], cur + spec["step"]), 2)
            why = (f"{ev['late']} of {ev['flushed']} held sentences were continued within {LATE_S:.0f} seconds of my answering, "
                   "so I am cutting you off. A longer window waits for the rest of your thought, at the cost of a slightly later answer.")
        elif ev["late"] == 0 and ev["merged"] / max(1, ev["merged"] + ev["flushed"]) < 0.10 and cur > spec["lo"]:
            new = round(max(spec["lo"], cur - 0.2), 2)
            why = (f"In {ev['flushed']} holds you never continued, and only {ev['merged']} were joined, "
                   "so the wait is mostly delay. A shorter window answers sooner.")
        else:
            return None
        return Proposal(key, cur, new, why, ev)

    def explain(self) -> str:
        ev = self.evidence(self._since_last_change())
        p = self.propose()
        head = (f"I can adjust one thing about myself: how long I wait for you to finish a thought (now {self.current('merge_window_s')} s, "
                f"allowed {TUNABLES['merge_window_s']['lo']} to {TUNABLES['merge_window_s']['hi']}). I never adjust my voice check, wake rules, limits or permissions.")
        if p:
            return head + " Proposal: " + p.text() + " Say 'apply the adjustment' to do it. It is reversible."
        if ev["flushed"] < MIN_HOLDS:
            return head + f" I have only seen {ev['flushed']} held sentences since the last change; I need {MIN_HOLDS} before proposing anything."
        return head + f" From {ev['flushed']} held sentences the current wait looks fine ({ev['late']} continued late), so I propose nothing."

    # ------------------------------------------------------------------ applying
    def apply(self, prop: Optional[Proposal] = None, user_initiated: bool = True) -> str:
        if not user_initiated and not (self.settings.get("level") >= 2 and self.settings.get("auto_adapt")):
            return "Unattended adjustment is off. Only you can apply one right now."
        prop = prop or self.propose()
        if prop is None:
            return "There is nothing to adjust: " + self.explain().split("Proposal:")[-1].strip()
        spec = TUNABLES.get(prop.key)
        if spec is None or any(w in prop.key for w in FORBIDDEN_WORDS):
            return f"{prop.key} is not something I am allowed to adjust."
        if not (spec["lo"] <= prop.new <= spec["hi"]) or abs(prop.new - prop.old) > spec["step"] + 1e-9:
            return "That change is outside the safe limits, so I refused it."
        s = self._state()
        entry = {"id": f"A-{len(s['history']) + 1:03d}", "key": prop.key, "old": prop.old, "new": prop.new, "at": self.clock(),
                 "evidence": prop.evidence, "first_p50": self._first_sound_p50(self.clock() - 7 * DAY), "status": "applied"}
        s["history"].append(entry)
        s["overlay"][prop.key] = prop.new
        self._save(s)
        self.evolution.add("adapt", f"{prop.key} {prop.old} to {prop.new}", adjustment=entry["id"], why=prop.why[:300], evidence=prop.evidence)
        if self.live:
            self.live(prop.key, prop.new)
        return f"Adjusted {prop.key} from {prop.old} to {prop.new}. I will review it after {REVIEW_HOLDS} more held sentences and undo it myself if it made things worse."

    def undo(self, reason: str = "you asked", entry_id: str = "") -> str:
        s = self._state()
        live = [e for e in s["history"] if e["status"] in ("applied", "kept") and (not entry_id or e["id"] == entry_id)]
        if not live:
            return "There is no adjustment to undo."
        e = live[-1]
        e["status"], e["reverted_at"] = "reverted", self.clock()
        if e["old"] == self._default(e["key"]):
            s["overlay"].pop(e["key"], None)
        else:
            s["overlay"][e["key"]] = e["old"]
        self._save(s)
        self.evolution.add("adapt_revert", f"{e['key']} back to {e['old']}", adjustment=e["id"], reason=reason[:300])
        if self.live:
            self.live(e["key"], float(e["old"]))
        return f"Undone: {e['key']} is back to {e['old']}."

    # ------------------------------------------------------------------ did it help?
    def review(self) -> List[str]:
        """Judge each unreviewed adjustment once enough new evidence exists. A change that made things worse is reverted."""
        out = []
        s = self._state()
        for e in [x for x in s["history"] if x["status"] == "applied"]:
            after = self.evidence(e["at"])
            if after["flushed"] < REVIEW_HOLDS:
                continue
            p50 = self._first_sound_p50(e["at"])
            worse = []
            if after["late_rate"] > e["evidence"].get("late_rate", 0.0) + 0.10:
                worse.append(f"late continuations rose from {e['evidence'].get('late_rate')} to {after['late_rate']}")
            if p50 is not None and e.get("first_p50") is not None and p50 > e["first_p50"] + 0.3:
                worse.append(f"first sound slowed from {e['first_p50']} s to {p50} s")
            if worse:
                out.append(self.undo("made things worse: " + "; ".join(worse), e["id"]) + " It made things worse: " + "; ".join(worse) + ".")
            else:
                s2 = self._state()
                for x in s2["history"]:
                    if x["id"] == e["id"]:
                        x["status"] = "kept"
                self._save(s2)
                self.evolution.add("note", f"kept adjustment {e['id']}", adjustment=e["id"], late_rate=after["late_rate"], first_p50=p50)
                out.append(f"Kept {e['id']}: after {after['flushed']} more held sentences nothing I can measure got worse.")
            s = self._state()
        return out
