"""The evolution history: an append-only record of everything the improvement engine investigated, changed, tested, deployed or undid.

Nothing here is ever edited or removed by the assistant: records are only added. Each says what happened, why, and the evidence, so
"show me what you have improved" is answered from the record and never from memory or imagination."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("plan", "develop", "evaluate", "deploy", "refused", "rollback", "adapt", "adapt_revert", "schedule", "kill", "note")


class EvolutionLog:
    def __init__(self, path: Optional[Path] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = Path(path or ROOT / "data" / "evolution.jsonl"), clock
        self._lock = threading.Lock()

    def all(self) -> List[Dict]:
        try:
            lines = self.path.read_text().splitlines()
        except OSError:
            return []
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
        return out

    def add(self, kind: str, title: str, **fields) -> Dict:
        assert kind in KINDS, kind
        with self._lock:
            n = len(self.all()) + 1
            rec = {"id": f"E-{n:04d}", "time": time.strftime("%Y-%m-%d %H:%M", time.localtime(self.clock())), "kind": kind, "title": title[:160], **fields}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            try:
                self.path.chmod(0o600)
            except OSError:
                pass
        return rec

    def recent(self, n: int = 10, kinds: Optional[tuple] = None) -> List[Dict]:
        rows = [r for r in self.all() if not kinds or r["kind"] in kinds]
        return rows[-n:]

    def last(self, kind: str) -> Optional[Dict]:
        rows = self.recent(1, (kind,))
        return rows[0] if rows else None

    def text(self, n: int = 8) -> str:
        rows = self.recent(n)
        if not rows:
            return "I haven't improved anything yet, so there is no history. Nothing has been invented to fill it."
        return f"My last {len(rows)} recorded steps:\n" + "\n".join(f"- {r['time']} {r['id']} [{r['kind']}] {r['title']}" for r in reversed(rows))
