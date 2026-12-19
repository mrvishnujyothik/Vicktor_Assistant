"""Weakness detector: reads the telemetry for a time window and raises an issue only when the evidence clears a stated threshold.

Every rule has a fixed threshold, a minimum number of samples (so a few odd lines never raise an alarm), a suspected cause that comes
from the numbers themselves, and a proposed solution. It proposes; it does not change anything."""
from __future__ import annotations

import re
import statistics
from typing import List, Optional

from .backlog import Backlog, Issue
from .telemetry import TARGET_FIRST_AUDIO, Telemetry

HALLUCINATIONS = ("thank you", "thanks for watching", "thank you for watching", "you", "bye", "so", "okay", "mm-hmm", "mhm")


def _med(xs: List[float]) -> Optional[float]:
    return round(statistics.median(xs), 1) if xs else None


class Detector:
    def __init__(self, telemetry: Telemetry, backlog: Backlog, min_samples: int = 10):
        self.t, self.b, self.min_n = telemetry, backlog, min_samples

    def run(self, since: float = 0.0) -> List[Issue]:
        found: List[Issue] = []
        for rule in (self.unsure_speech, self.owner_rejected, self.hallucination_suspects, self.slow_first_sound, self.action_failures,
                     self.recall_misses, self.brain_fallback, self.resources):
            try:
                issue = rule(since)
            except Exception:                                      # noqa: BLE001  (one broken rule must not hide the others)
                issue = None
            for i in (issue if isinstance(issue, list) else [issue]):
                if i is not None:
                    found.append(self.b.upsert(i))
        return found

    # -- voice ----------------------------------------------------------------------------------------------
    def unsure_speech(self, since: float) -> Optional[Issue]:
        lines = self.t.addressed_lines(since)                              # only what was meant for me: TV and room chatter do not count
        if len(lines) < self.min_n:
            return None
        low = [e for e in lines if e.get("quality") == "low"]
        rate = len(low) / len(lines)
        if rate <= 0.20:
            return None
        levels = [e["dbfs"] for e in self.t.events("utterance", since) if e["outcome"] == "heard" and e.get("quality") == "low" and e.get("dbfs") is not None]
        db = _med(levels) if len(levels) >= 5 else None
        quiet = db is not None and db < -45
        cause = ("The microphone signal is too quiet." if quiet else "Background noise or the recogniser's limits; the level itself is not the problem."
                 if db is not None else "Not yet known: the recorded lines carry no level data, so the mic level cannot be ruled in or out.")
        fix = ("Raise the EMEET input level or sit closer, then re-enrol the voice." if quiet else
               "Compare recognisers on saved clips of these lines, and review the room noise." if db is not None else
               "Use 'Record 1.5 s' in Details to check the level, then compare recognisers on saved clips.")
        return Issue("voice:unsure-speech", "voice", f"{round(100 * rate)}% of what you say to me is marked unsure", "high" if rate > 0.4 else "medium",
                     [f"{len(low)} of {len(lines)} lines meant for me were low quality"] + ([f"median level of the low lines {db} dBFS"] if db is not None else [])
                     + [f"e.g. {e.get('text', '')!r}" for e in low[:3]], cause, fix, "Fewer 'did you mean' questions and fewer missed commands.", cost=2)

    def owner_rejected(self, since: float) -> Optional[Issue]:
        # only lines that carried my name: a line from the TV that merely scores 0.35 says nothing about your voice
        bord = [e for e in self.t.events("heard", since) if e["outcome"] == "ignored" and e.get("woke") and e.get("score") is not None
                and 0.30 <= float(e["score"]) < 0.40 and e.get("status") != "verified" and not e.get("typed")]
        if len(bord) < 3:
            return None
        sc = sorted(float(e["score"]) for e in bord)
        return Issue("voice:owner-borderline", "voice", "Lines that call my name are often scored just under the acceptance threshold", "high",
                     [f"{len(bord)} lines that called my name scored {sc[0]}-{sc[-1]} against a 0.40 threshold"] + [f"e.g. {e.get('text', '')!r}" for e in bord[:3]],
                     "Probably your own voice, scored low because the profile was enrolled at a different distance or level. Another person calling my name would look the same.",
                     "Re-enrol at your usual distance on the EMEET. Do not lower the threshold: that also lets other voices in.",
                     "Your commands are accepted without repeating them, with no loss of safety.", cost=1)

    def hallucination_suspects(self, since: float) -> Optional[Issue]:
        ut = [e for e in self.t.events("utterance", since) if e["outcome"] == "heard"] + self.t.addressed_lines(since)
        sus = [e for e in ut if re.sub(r"[^a-z' -]", "", str(e.get("text", "")).lower()).strip() in HALLUCINATIONS]
        if len(sus) < 3:
            return None
        return Issue("voice:invented-phrases", "voice", "Short stock phrases ('Thank you.') are being accepted as speech", "medium",
                     [f"{len(sus)} lines were only a stock phrase"] + [f"e.g. {e.get('text', '')!r} at {e.get('dbfs')} dBFS" for e in sus[:3]],
                     "The recogniser produces these from quiet noise or TV; they are not reliably something you said.",
                     "Reject a stock phrase when the clip is quiet and the two recognisers disagree.", "Fewer invented lines and fewer stray replies.", cost=2)

    # -- performance -------------------------------------------------------------------------------------------
    def slow_first_sound(self, since: float) -> Optional[Issue]:
        fa = self.t.latency("first_audio", since)
        if not fa or fa["n"] < 5 or fa["p50"] <= TARGET_FIRST_AUDIO:
            return None
        stages = {s: self.t.latency(s, since) for s in ("stt", "claude_first")}
        worst = max((s for s in stages if stages[s]), key=lambda s: stages[s]["p50"], default=None)
        cause = (f"The largest measured stage is {worst} (median {stages[worst]['p50']} s)." if worst else "No stage breakdown is available.")
        return Issue("performance:first-sound", "performance", f"First sound takes {fa['p50']} s at the median, against a {TARGET_FIRST_AUDIO} s target",
                     "high" if fa["p50"] > 2 * TARGET_FIRST_AUDIO else "medium",
                     [f"first sound median {fa['p50']} s, 95th {fa['p95']} s, 99th {fa['p99']} s over {fa['n']} replies",
                      f"within target: {round(100 * (self.t.within_target(since) or 0))}% of replies"] + [f"{s}: median {v['p50']} s, 95th {v['p95']} s" for s, v in stages.items() if v],
                     cause, "Answer simple requests locally, shorten the first sentence, and keep the slowest stage warm.",
                     f"Replies start within {TARGET_FIRST_AUDIO} s more often.", cost=3)

    def resources(self, since: float) -> Optional[Issue]:
        r = self.t.resources(since)
        if len(r) < 5:
            return None
        mem, cpu = [x["mem"] for x in r], [x["cpu"] for x in r]
        if statistics.median(mem) < 90 and statistics.mean(cpu) < 85:
            return None
        return Issue("performance:resources", "performance", "The Mac is running close to its memory or CPU limit", "medium",
                     [f"memory median {round(statistics.median(mem))}%", f"CPU mean {round(statistics.mean(cpu))}%", f"{len(r)} samples"],
                     "Several large models are resident at once.", "Unload an unused model or lower the second-opinion model's use.",
                     "Fewer stalls and no swapping.", cost=2)

    # -- execution / memory / brain -------------------------------------------------------------------------------
    def action_failures(self, since: float) -> List[Issue]:
        by: dict = {}
        for e in self.t.events("action", since):
            if e["outcome"] == "failed":
                by.setdefault(e.get("kind", "?"), []).append(e)
        out = []
        for kind, es in by.items():
            if len(es) >= 3:
                out.append(Issue(f"execution:{kind}-fails", "execution", f"'{kind}' keeps failing ({len(es)} times)", "medium",
                                 [f"{e.get('describe', '')}: {e.get('result', '')}" for e in es[:4]],
                                 "Usually a misheard name or a missing target, not the action itself.",
                                 "Check the target before asking for confirmation, and answer with the closest match.", "Fewer pointless confirmations.", cost=2))
        return out

    def recall_misses(self, since: float) -> Optional[Issue]:
        miss = [e for e in self.t.events("action", since) if e.get("kind") == "recall" and "don't have anything" in str(e.get("result", ""))]
        if len(miss) < 3:
            return None
        return Issue("memory:recall-misses", "memory", f"Asked what I remember {len(miss)} times and found nothing", "medium",
                     [f"{e.get('describe', '')}: {e.get('result', '')}" for e in miss[:4]],
                     "Facts said in conversation are only saved when they look like a statement about you, and the small local model misses some.",
                     "Widen what counts as worth remembering and check what Hindsight extracted.", "Preferences you state are remembered.", cost=3)

    def brain_fallback(self, since: float) -> Optional[Issue]:
        deg = [e for e in self.t.events("brain", since) if e["outcome"] == "degraded"]
        if not deg:
            return None
        return Issue("intelligence:brain-fallback", "intelligence", f"Claude was unavailable or limited {len(deg)} time(s) and a smaller brain answered", "medium",
                     [f"{e.get('detail', '')}" for e in deg[:3]],
                     "The subscription allowance for the period ran low, or Claude could not be reached.",
                     "Route simple requests to local rules first so the allowance lasts, and watch daily use.", "Fewer answers from the small backup model.", cost=3)
