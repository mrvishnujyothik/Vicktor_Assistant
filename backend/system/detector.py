"""Weakness detector: reads the telemetry for a time window and raises an issue only when the evidence clears a stated threshold.

Every rule has a fixed threshold, a minimum number of samples (so a few odd lines never raise an alarm), a suspected cause that comes
from the numbers themselves, and a proposed solution. It proposes; it does not change anything."""
from __future__ import annotations

import difflib
import re
import statistics
from typing import List, Optional, Tuple

from backend.memory.store import _terms
from .backlog import Backlog, Issue
from .telemetry import TARGET_FIRST_AUDIO, Telemetry

HALLUCINATIONS = ("thank you", "thanks for watching", "thank you for watching", "you", "bye", "so", "okay", "mm-hmm", "mhm")


def _med(xs: List[float]) -> Optional[float]:
    return round(statistics.median(xs), 1) if xs else None


class Detector:
    def __init__(self, telemetry: Telemetry, backlog: Backlog, min_samples: int = 10, memory=None, profile=None):
        self.t, self.b, self.min_n = telemetry, backlog, min_samples
        self.memory, self.profile = memory, profile                 # optional: the notes and the learned profile, for the memory rules

    def run(self, since: float = 0.0) -> List[Issue]:
        found: List[Issue] = []
        for rule in (self.unsure_speech, self.owner_rejected, self.hallucination_suspects, self.slow_first_sound, self.action_failures,
                     self.recall_misses, self.brain_fallback, self.resources,
                     self.names_misheard, self.wake_retries, self.room_audio, self.false_interruptions,
                     self.owner_corrections, self.repeated_replies, self.recall_then_correction,
                     self.duplicate_notes, self.stale_memory, self.unstable_facts,
                     self.unknown_app_targets, self.repeated_actions, self.slow_stages, self.error_bursts):
            try:
                issue = rule(since)
            except Exception:                                      # noqa: BLE001  (one broken rule must not hide the others)
                issue = None
            for i in (issue if isinstance(issue, list) else [issue]):
                if i is not None:
                    found.append(self.b.upsert(i))
        if since > 0:                                                  # a whole-history check has no window to say 'no longer'
            self.b.mark_unseen({i.fingerprint for i in found})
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
                     + [f"e.g. {e.get('text', '')!r}" for e in low[:3]], cause, fix, "Fewer 'did you mean' questions and fewer missed commands.", cost=2, occurrences=max(1, int(len(low))), impact=round(rate, 2))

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
                     "Your commands are accepted without repeating them, with no loss of safety.", cost=1, occurrences=max(1, int(len(bord))),
                     impact=round(len(bord) / max(1, len(bord) + len(self.t.addressed_lines(since))), 2))

    def hallucination_suspects(self, since: float) -> Optional[Issue]:
        ut = [e for e in self.t.events("utterance", since) if e["outcome"] == "heard"] + self.t.addressed_lines(since)
        sus = [e for e in ut if re.sub(r"[^a-z' -]", "", str(e.get("text", "")).lower()).strip() in HALLUCINATIONS]
        if len(sus) < 3:
            return None
        return Issue("voice:invented-phrases", "voice", "Short stock phrases ('Thank you.') are being accepted as speech", "medium",
                     [f"{len(sus)} lines were only a stock phrase"] + [f"e.g. {e.get('text', '')!r} at {e.get('dbfs')} dBFS" for e in sus[:3]],
                     "The recogniser produces these from quiet noise or TV; they are not reliably something you said.",
                     "Reject a stock phrase when the clip is quiet and the two recognisers disagree.", "Fewer invented lines and fewer stray replies.", cost=2, occurrences=max(1, int(len(sus))),
                     impact=round(min(1.0, len(sus) / max(1, len(ut))), 2))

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
                     f"Replies start within {TARGET_FIRST_AUDIO} s more often.", cost=3, occurrences=max(1, int(fa['n'] - round((self.t.within_target(since) or 0) * fa['n']))), impact=round(1 - (self.t.within_target(since) or 0), 2))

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
                     "Fewer stalls and no swapping.", cost=2, occurrences=max(1, int(len(r))))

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
                                 "Check the target before asking for confirmation, and answer with the closest match.", "Fewer pointless confirmations.", cost=2, occurrences=max(1, int(len(es)))))
        return out

    def recall_misses(self, since: float) -> Optional[Issue]:
        miss = [e for e in self.t.events("action", since) if e.get("kind") == "recall" and "don't have anything" in str(e.get("result", ""))]
        if len(miss) < 3:
            return None
        return Issue("memory:recall-misses", "memory", f"Asked what I remember {len(miss)} times and found nothing", "medium",
                     [f"{e.get('describe', '')}: {e.get('result', '')}" for e in miss[:4]],
                     "Facts said in conversation are only saved when they look like a statement about you, and the small local model misses some.",
                     "Widen what counts as worth remembering and check what Hindsight extracted.", "Preferences you state are remembered.", cost=3, occurrences=max(1, int(len(miss))))

    def brain_fallback(self, since: float) -> Optional[Issue]:
        deg = [e for e in self.t.events("brain", since) if e["outcome"] == "degraded"]
        if not deg:
            return None
        return Issue("intelligence:brain-fallback", "intelligence", f"Claude was unavailable or limited {len(deg)} time(s) and a smaller brain answered", "medium",
                     [f"{e.get('detail', '')}" for e in deg[:3]],
                     "The subscription allowance for the period ran low, or Claude could not be reached.",
                     "Route simple requests to local rules first so the allowance lasts, and watch daily use.", "Fewer answers from the small backup model.", cost=3, occurrences=max(1, int(len(deg))))

    # ======================================================================================================
    # Phase 4: the rest of the spec's list. Each rule says what it saw, what it does not know, and who is affected.
    # ======================================================================================================
    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9']+", str(text).lower()))

    # -- voice ----------------------------------------------------------------------------------------------
    GREET = {"hello", "hey", "hi", "ok", "okay"}
    KNOWN_NAMES = None

    def _known_names(self) -> set:
        if Detector.KNOWN_NAMES is None:
            from backend.voice import wake_word as w
            Detector.KNOWN_NAMES = set(w.ALIASES) | set(w._NAMES["vicktor"][0]) | set(w._NAMES["doom"][0]) | {"vicktor", "doom", "jarvis"}
        return Detector.KNOWN_NAMES

    def names_misheard(self, since: float) -> Optional[Issue]:
        """'Hello <something that sounds like a name>' that was not accepted as either name."""
        known = self._known_names()
        bad = []
        for e in self.t.events("heard", since):
            if e["outcome"] != "ignored" or e.get("typed"):
                continue
            w = re.findall(r"[a-z']+", str(e.get("text", "")).lower())
            if len(w) < 2 or w[0] not in self.GREET or w[1] in known:
                continue
            near = max(difflib.SequenceMatcher(None, w[1], "vicktor").ratio(), difflib.SequenceMatcher(None, w[1], "doom").ratio())
            if near >= 0.5 and len(w[1]) >= 3 and len(w) <= 8:
                bad.append((w[1], e))
        if len(bad) < 3:
            return None
        words = sorted({w for w, _ in bad})
        return Issue("voice:names-misheard", "voice", f"My names are heard wrongly ({', '.join(words[:5])})", "medium",
                     [f"{len(bad)} greetings were ignored because the name came out as: {', '.join(words)}"] + [f"e.g. {e.get('text', '')!r}" for _, e in bad[:3]],
                     "The recogniser spells the name differently from the spellings the wake matcher accepts.",
                     "Add these spellings as aliases (only the ones that really were you), or give the recogniser my names as a vocabulary hint.",
                     "Calling me works on the first try.", cost=1, occurrences=max(1, int(len(bad))), risk=1, impact=min(1.0, len(bad) / max(1, self.t.count("heard", since=since))))

    def wake_retries(self, since: float) -> Optional[Issue]:
        """You said something, it was ignored, and within 20 s you said nearly the same thing with my name: a missed activation."""
        ev = sorted((e for e in self.t.events("heard", since) if not e.get("typed")), key=lambda e: e["ts"])
        pairs: List[Tuple[dict, dict]] = []
        for i, e in enumerate(ev):
            if e["outcome"] != "ignored" or e.get("woke") or float(e.get("score") or 0) < 0.40 or len(self._norm(e.get("text", "")).split()) < 3:
                continue
            for f in ev[i + 1:i + 6]:
                if f["ts"] - e["ts"] > 20:
                    break
                if f["outcome"] == "accepted" and f.get("woke") and difflib.SequenceMatcher(None, self._norm(e["text"]), self._norm(f["text"])).ratio() >= 0.6:
                    pairs.append((e, f))
                    break
        if len(pairs) < 3:
            return None
        return Issue("voice:wake-retries", "voice", f"You had to repeat yourself with my name {len(pairs)} times", "medium",
                     [f"{len(pairs)} lines in your voice were ignored, then repeated within 20 s with the name"] + [f"e.g. {a.get('text', '')!r} -> {b.get('text', '')!r}" for a, b in pairs[:3]],
                     "Standing by waits for 'Hello <name>'; the first attempt had no name, or the name was not heard.",
                     "Keep the conversation window open a little longer after a reply, and accept the bare name anywhere in the sentence.",
                     "Fewer repeated requests.", cost=2, occurrences=max(1, int(len(pairs))), risk=1, impact=min(1.0, len(pairs) / max(1, len(self.t.addressed_lines(since)))))

    def room_audio(self, since: float) -> Optional[Issue]:
        heard = [e for e in self.t.events("heard", since) if not e.get("typed")]
        if len(heard) < 50:
            return None
        other = [e for e in heard if e["outcome"] == "ignored" and not e.get("woke") and float(e.get("score") or 0) < 0.30]
        share = len(other) / len(heard)
        if share < 0.6:
            return None
        return Issue("voice:room-audio", "voice", f"{round(100 * share)}% of what the mic hears is not you", "info",
                     [f"{len(other)} of {len(heard)} lines were other voices or media (voice match under 0.30)"] + [f"e.g. {e.get('text', '')!r}" for e in other[:3]],
                     "A TV, video or other people near the microphone.",
                     "Mute the mic or use push-to-talk while media plays. The voice gate is already rejecting these lines, so this is load and noise, not wrong actions.",
                     "Less processing and fewer chances of a stray line being accepted.", cost=1, occurrences=max(1, int(len(other))), risk=0, impact=0.0)       # rejected noise does not hurt your requests, so it carries no impact

    def false_interruptions(self, since: float) -> Optional[Issue]:
        ints = sorted(self.t.events("interrupt", since), key=lambda e: e["ts"])
        if len(ints) < 3:
            return None
        heard = sorted((e for e in self.t.events("heard", since) if e["outcome"] == "accepted"), key=lambda e: e["ts"])
        lone = [e for e in ints if not any(0 <= h["ts"] - e["ts"] <= 8 for h in heard)]
        if len(lone) < 3 or len(lone) / len(ints) < 0.4:
            return None
        return Issue("voice:false-interruptions", "voice", f"{len(lone)} of {len(ints)} interruptions were followed by nothing from you", "medium",
                     [f"{len(lone)} interrupted replies had no accepted line from you within 8 s"],
                     "The mic picked up something that was not you (the reply itself, the room) and cut me off.",
                     "Only let the verified owner's voice interrupt, and raise the interruption threshold if it keeps happening.",
                     "Replies are finished.", cost=2, occurrences=max(1, int(len(lone))), risk=2, impact=round(len(lone) / len(ints), 2))

    # -- intelligence --------------------------------------------------------------------------------------
    CORRECTION = re.compile(r"^(?:no|nope|wrong|incorrect|that'?s (?:not|wrong|incorrect)|not what i (?:asked|said|meant)|i (?:said|meant|asked)|"
                            r"you (?:didn'?t|did not|misunderstood|got (?:it|that) wrong)|that was wrong)\b", re.I)

    def _corrections(self, since: float) -> List[dict]:
        return [e for e in self.t.addressed_lines(since) if self.CORRECTION.match(str(e.get("text", "")).strip())]

    def owner_corrections(self, since: float) -> Optional[Issue]:
        lines = self.t.addressed_lines(since)
        corr = self._corrections(since)
        if len(lines) < self.min_n or len(corr) < 3 or len(corr) / len(lines) < 0.05:
            return None
        return Issue("intelligence:corrections", "intelligence", f"You corrected me {len(corr)} times ({round(100 * len(corr) / len(lines))}% of what you said)", "medium",
                     [f"{len(corr)} of {len(lines)} lines started like a correction"] + [f"e.g. {e.get('text', '')!r}" for e in corr[:4]],
                     "Either I misheard, misread the request, or answered the wrong question. These lines do not say which; some are corrections of a fact, not a fault.",
                     "Review these lines with the replies before them, then fix the common pattern (wrong action, wrong name, wrong assumption).",
                     "Fewer requests that have to be repeated.", cost=3, occurrences=max(1, int(len(corr))), risk=1, impact=round(len(corr) / len(lines), 2))

    def repeated_replies(self, since: float) -> Optional[Issue]:
        counts: dict = {}
        for e in self.t.events("reply", since):
            k = self._norm(e.get("text", ""))
            if len(k) >= 25:
                counts.setdefault(k, []).append(e)
        rep = {k: v for k, v in counts.items() if len(v) >= 3}
        if not rep:
            return None
        k, v = max(rep.items(), key=lambda kv: len(kv[1]))
        return Issue("intelligence:repeated-replies", "intelligence", f"I said the same thing {len(v)} times", "low",
                     [f"{len(v)}x: {v[0].get('text', '')!r}"] + [f"{len(vv)}x: {vv[0].get('text', '')!r}" for kk, vv in list(rep.items())[:3] if kk != k],
                     "A stock phrase or a repeated answer to a repeated question.", "Vary or skip the repeated phrase, and remember what was already said this session.",
                     "Less nagging.", cost=1, occurrences=max(1, int(len(v))), risk=0, impact=0.0)

    # -- memory ---------------------------------------------------------------------------------------------
    def recall_then_correction(self, since: float) -> Optional[Issue]:
        ev = sorted(self.t.events("action", since) + self._corrections(since), key=lambda e: e["ts"])
        hits = [(a, b) for a, b in zip(ev, ev[1:]) if a.get("kind") == "recall" and "kind" not in b and b["ts"] - a["ts"] <= 30]
        if len(hits) < 2:
            return None
        return Issue("memory:wrong-recall", "memory", f"You corrected me right after a memory answer {len(hits)} times", "medium",
                     [f"{len(hits)} recalls were followed within 30 s by a correction"] + [f"e.g. asked {a.get('describe', '')!r}, then {b.get('text', '')!r}" for a, b in hits[:3]],
                     "Recall returned something that did not match what was asked (keyword matching, or an outdated note).",
                     "Show which note was used, rank by closeness and age, and ask when two notes disagree.", "Right answers from memory.", cost=3, occurrences=max(1, int(len(hits))), risk=1)

    def duplicate_notes(self, since: float) -> Optional[Issue]:
        if self.memory is None:
            return None
        rows = self.memory.all(500)
        sets = [(r, frozenset(_terms(r["text"]))) for r in rows]
        dups: List[Tuple[dict, dict]] = []
        for i, (a, sa) in enumerate(sets):
            for b, sb in sets[i + 1:]:
                if len(sa) >= 3 and len(sb) >= 3 and len(sa & sb) / len(sa | sb) >= 0.8:
                    dups.append((a, b))
        if not dups:
            return None
        return Issue("memory:duplicate-notes", "memory", f"{len(dups)} saved note{'s are' if len(dups) != 1 else ' is'} near-duplicates", "low",
                     [f"#{a['id']} {a['text']!r} ~ #{b['id']} {b['text']!r}" for a, b in dups[:4]],
                     "The same thing was saved twice in slightly different words.", "Offer to merge the pair, keeping the newer wording.", "A tidier memory and no double answers.", cost=1, occurrences=max(1, int(len(dups))), risk=2)

    def stale_memory(self, since: float) -> Optional[Issue]:
        old = []
        if self.memory is not None:
            now = self.t.clock()
            old += [f"note #{r['id']} ({r['kind']}) {r['text']!r}, {int((now - r['updated']) / 86400)} days old"
                    for r in self.memory.all(500) if r["kind"] in ("task", "problem") and now - r["updated"] > 30 * 86400]
        if self.profile is not None:
            old += [f"your {f['slot']}: {f['value']} (confidence {f['effective']})" for f in self.profile.active() if f["effective"] < 0.5]
        if not old:
            return None
        return Issue("memory:outdated", "memory", f"{len(old)} remembered thing{'s' if len(old) != 1 else ''} may be out of date", "low",
                     old[:5], "Tasks and problems that were never closed, and facts you have not repeated for a long time.",
                     "Ask you to confirm or drop them, one at a time.", "Memory you can trust.", cost=2, occurrences=max(1, int(len(old))), risk=1)

    def unstable_facts(self, since: float) -> Optional[Issue]:
        if self.profile is None:
            return None
        flip = []
        for f in self.profile.active():
            hist = self.profile.history(f["slot"])
            if len(hist) >= 3:
                flip.append(f"your {f['slot']} was changed {len(hist) - 1} times: " + " -> ".join(h["value"] for h in hist))
        if not flip:
            return None
        return Issue("memory:conflicting-facts", "memory", f"{len(flip)} fact{'s keep' if len(flip) != 1 else ' keeps'} changing", "low", flip[:4],
                     "Either it really changes, or a wrong value was learned from a misheard line.", "Ask which value is right before changing it again.", "Fewer wrong facts.", cost=2, occurrences=max(1, int(len(flip))), risk=1)

    # -- execution ----------------------------------------------------------------------------------------------
    NOT_FOUND = re.compile(r"couldn't find an app(?:lication)? called ([^.]+)", re.I)

    def unknown_app_targets(self, since: float) -> Optional[Issue]:
        names = [m.group(1).strip().lower() for e in self.t.events("action", since) if (m := self.NOT_FOUND.search(str(e.get("result", ""))))]
        if len(names) < 3:
            return None
        return Issue("execution:unknown-apps", "execution", f"I was asked to open or close apps that don't exist {len(names)} times", "medium",
                     [f"names asked for: {', '.join(sorted(set(names))[:8])}"],
                     "Misheard names, or a mode or persona name taken for an app.",
                     "Match against the installed and running apps before acting, and teach the common mishearings as aliases.",
                     "No pointless 'couldn't find' answers.", cost=1, occurrences=max(1, int(len(names))), risk=1)

    def repeated_actions(self, since: float) -> Optional[Issue]:
        ev = sorted(self.t.events("action", since), key=lambda e: e["ts"])
        runs, seen = [], {}
        for e in ev:
            key = (e.get("kind"), e.get("describe"))
            seen.setdefault(key, []).append(e["ts"])
        for key, ts in seen.items():
            for i in range(len(ts) - 2):
                if ts[i + 2] - ts[i] <= 60:
                    runs.append(key)
                    break
        if not runs:
            return None
        return Issue("execution:repeated-actions", "execution", f"The same action ran three times within a minute ({len(runs)} kind{'s' if len(runs) != 1 else ''})", "low",
                     [f"{k[0]}: {k[1]}" for k in runs[:4]], "A request repeated because the first attempt seemed to fail, or a loop.",
                     "Say what happened the first time, so it is not asked again.", "Fewer redundant operations.", cost=1, occurrences=max(1, int(len(runs))), risk=0)

    # -- performance ---------------------------------------------------------------------------------------------
    STAGE_LIMITS = {"stt": (0.8, 2.0, "Speech recognition"), "claude_first": (1.5, 4.0, "Claude's first words"),
                    "memory_recall": (0.3, 0.7, "Long-term memory recall"), "barge_in": (0.4, 0.8, "Stopping when you talk over me"),
                    "stop_call": (0.4, 0.8, "Stopping on your word")}

    def slow_stages(self, since: float) -> List[Issue]:
        out = []
        for stage, (p50_max, p95_max, label) in self.STAGE_LIMITS.items():
            v = self.t.latency(stage, since)
            if not v or v["n"] < 10 or (v["p50"] <= p50_max and v["p95"] <= p95_max):
                continue
            slow = [x for x in self.t.latency_values(stage, since) if x > p95_max]
            out.append(Issue(f"performance:{stage}", "performance", f"{label} {'are' if label.endswith('words') else 'is'} slow: median {v['p50']} s, 95th percentile {v['p95']} s", "medium" if v["p50"] > p50_max else "low",
                             [f"n={v['n']}: p50 {v['p50']} s (limit {p50_max}), p95 {v['p95']} s (limit {p95_max}), p99 {v['p99']} s", f"{len(slow)} samples over {p95_max} s"],
                             "Measured only: the numbers do not say whether it is the model, the load on the Mac, or a long input.",
                             "Time the sub-steps, then act on the largest (model size, warm start, shorter input).", f"{label} within its limits.", cost=3, occurrences=max(1, int(len(slow))), risk=1,
                             impact=round(len(slow) / v["n"], 2)))
        return out

    def error_bursts(self, since: float) -> List[Issue]:
        by: dict = {}
        for e in self.t.events("error", since):
            by.setdefault(re.sub(r"\d+", "#", str(e.get("what", ""))), []).append(e)
        return [Issue(f"performance:errors:{k[:40]}", "performance", f"'{k}' failed {len(v)} times", "medium" if len(v) >= 10 else "low",
                      [f"{len(v)} errors of this kind"], "A service this depends on is down, slow or rejecting requests.", "Find which service, and check that its fallback was used.",
                      "Fewer failures.", cost=2, occurrences=max(1, int(len(v))), risk=0) for k, v in by.items() if len(v) >= 3]

    # -- what this detector cannot see ---------------------------------------------------------------------------
    BLIND_SPOTS = (
        ("Incorrect facts, unsupported claims, poor reasoning, wrong assumptions", "There is no ground truth in the logs. Only the evaluation suite (Phase 7) can measure this."),
        ("False wake-word activations", "A call that was not meant for me looks the same as a real one. It needs your 'that wasn't for you' feedback, which is not built yet."),
        ("Incomplete workflows", "A confirmation you decline is normal, so an unfinished one is not evidence of a fault."),
        ("Failed integrations other than Claude, the local model and memory", "Gmail, GitHub and social accounts are not connected, so there is nothing to observe."),
        ("Kannada-English accuracy", "Only English recognition models are installed, so Kannada cannot be measured at all."),
    )
