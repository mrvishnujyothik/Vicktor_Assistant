"""What Vicktor says and shows when asked how it is doing: real numbers from the telemetry, the open issues from the backlog,
and 'not enough data yet' when that is the truth. The first line is spoken; the rest is for the screen."""
from __future__ import annotations

import time
from typing import Callable

from .backlog import Backlog
from .detector import Detector
from .telemetry import TARGET_FIRST_AUDIO, Telemetry

MIN_FOR_REPORT = 5


class Insights:
    def __init__(self, telemetry: Telemetry, backlog: Backlog, detector: Detector, clock: Callable[[], float] = time.time):
        self.t, self.b, self.d, self.clock = telemetry, backlog, detector, clock

    def report(self, days: float = 1.0) -> str:
        since = self.clock() - days * 86400
        self.d.run(since)                                                   # refresh the backlog from this window first
        heard = self.t.addressed_lines(since)                              # lines meant for me, not room chatter
        fa, stt, cl = (self.t.latency(s, since) for s in ("first_audio", "stt", "claude_first"))
        acts = self.t.events("action", since)
        failed = sum(1 for e in acts if e["outcome"] == "failed")
        span = "in the last 24 hours" if days <= 1 else f"over the last {int(days)} days"
        if len(heard) < MIN_FOR_REPORT and not fa:
            return (f"I don't have enough recorded {span} to judge my performance yet: {len(heard)} things said to me and "
                    f"{fa['n'] if fa else 0} timed replies.\n" + self.b.text())
        low = sum(1 for e in heard if e.get("quality") == "low")
        parts = []
        if fa:
            ok = self.t.within_target(since)
            parts.append(f"first sound takes {fa['p50']} seconds at the median and {fa['p95']} at the 95th percentile, "
                         f"and {round(100 * (ok or 0))}% of replies start within the {TARGET_FIRST_AUDIO} second target")
        if heard:
            parts.append(f"{round(100 * low / len(heard))}% of the {len(heard)} things you said to me were marked unsure")
        if acts:
            parts.append(f"{failed} of {len(acts)} actions failed")
        top = self.b.open_issues()
        first = f"{span.capitalize()}: " + "; ".join(parts) + "." + (f" The biggest open issue is: {top[0].title}." if top else " Nothing is open in my backlog.")
        rows = []
        if fa:
            rows.append(f"- first sound (n={fa['n']}): p50 {fa['p50']} s, p95 {fa['p95']} s, p99 {fa['p99']} s")
        if stt:
            rows.append(f"- speech recognition (n={stt['n']}): p50 {stt['p50']} s, p95 {stt['p95']} s")
        if cl:
            rows.append(f"- Claude's first words (n={cl['n']}): p50 {cl['p50']} s, p95 {cl['p95']} s")
        rows += [f"- {i.id} [{i.severity}, seen {i.occurrences}x, {i.status}, priority {i.priority()}] {i.title}" for i in top[:5]]
        return first + ("\n" + "\n".join(rows) if rows else "")

    def blind_spots_text(self) -> str:
        from .detector import Detector
        return (f"There are {len(Detector.BLIND_SPOTS)} things about myself I cannot measure yet.\n"
                + "\n".join(f"- {what}: {why}" for what, why in Detector.BLIND_SPOTS))

    def backlog_text(self) -> str:
        return self.b.text()
