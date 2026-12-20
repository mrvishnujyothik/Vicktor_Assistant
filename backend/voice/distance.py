"""Scoring for the distance test: how far from the microphone can you stand before it stops hearing you correctly?

Pure functions (no audio, no models) so the rules are tested. The recording and transcription live in scripts/distance_test.py."""
from __future__ import annotations

from typing import Dict, List, Optional

LINES = ["Hello, Vicktor.", "What time is it?", "Open Safari.", "Doom, stop.", "Set the volume to thirty.",
         "Remember that I study every evening.", "Hello, Doom.", "Take a screenshot."]

# A distance is "reliable" when almost every line is understood, "marginal" when most are, otherwise "unreliable".
RELIABLE = {"wer": 0.15, "missed": 0.10}
MARGINAL = {"wer": 0.30, "missed": 0.25}


def _mean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarise(rows: List[dict], noise: Dict[float, float]) -> List[dict]:
    """One summary per distance. A row: distance, ref, text, wer, quality ('ok'|'low'|'rejected'), speech_dbfs and optionally
    score (voice match), status, woke. `noise` maps distance -> room-tone level (dBFS) recorded at that distance."""
    out = []
    for d in sorted({r["distance"] for r in rows}):
        rs = [r for r in rows if r["distance"] == d]
        n = len(rs)
        missed = sum(1 for r in rs if r.get("quality") == "rejected" or not (r.get("text") or "").strip())
        speech = _mean([r.get("speech_dbfs") for r in rs])
        floor = noise.get(d)
        named = [r for r in rs if r.get("expects_wake")]
        s = {
            "distance": d, "n": n,
            "exact": sum(1 for r in rs if r["wer"] == 0),
            "mean_wer": sum(r["wer"] for r in rs) / n,
            "missed": missed, "missed_rate": missed / n,
            "unsure": sum(1 for r in rs if r.get("quality") == "low"),
            "speech_dbfs": speech, "noise_dbfs": floor,
            "snr_db": (speech - floor) if speech is not None and floor is not None else None,
            "mean_score": _mean([r.get("score") for r in rs]),
            "verified": sum(1 for r in rs if r.get("status") == "verified"),
            "scored": sum(1 for r in rs if r.get("score") is not None),
            "wake_hits": sum(1 for r in named if r.get("woke")), "wake_n": len(named),
        }
        s["grade"] = grade(s)
        out.append(s)
    return out


def grade(s: dict) -> str:
    if s["mean_wer"] <= RELIABLE["wer"] and s["missed_rate"] <= RELIABLE["missed"]:
        return "reliable"
    if s["mean_wer"] <= MARGINAL["wer"] and s["missed_rate"] <= MARGINAL["missed"]:
        return "marginal"
    return "unreliable"


def reach(summaries: List[dict]) -> Optional[float]:
    """The farthest distance up to which every tested distance is reliable (None if even the nearest is not)."""
    best = None
    for s in sorted(summaries, key=lambda x: x["distance"]):
        if s["grade"] != "reliable":
            break
        best = s["distance"]
    return best


def advice(summaries: List[dict]) -> List[str]:
    """Plain next steps from the numbers, never from a guess about the room."""
    tips, far = [], sorted(summaries, key=lambda x: x["distance"])
    for s in far:
        if s["grade"] == "reliable":
            continue
        if s["snr_db"] is not None and s["snr_db"] < 12:
            tips.append(f"{s['distance']:g} m: speech is only {s['snr_db']:.0f} dB above the room noise. Raise the mic input volume in macOS, "
                        "cut the noise (fan, TV) or move the microphone closer; software cannot add what was not recorded.")
        elif s["speech_dbfs"] is not None and s["speech_dbfs"] < -45:
            tips.append(f"{s['distance']:g} m: the mic delivers very quiet speech ({s['speech_dbfs']:.0f} dBFS). Raise the input volume in "
                        "System Settings > Sound > Input, then repeat the test.")
        else:
            tips.append(f"{s['distance']:g} m: the level is fine but words are lost, which usually means echo or reverb in the room. "
                        "Soft furnishings help, and so does pointing the mic at you.")
        if s["scored"] and s["mean_score"] is not None and s["mean_score"] < 0.40:
            tips.append(f"{s['distance']:g} m: your voice match drops to {s['mean_score']:.2f} (gate 0.40). Re-enrol from this distance so the profile has seen it.")
    return tips


def format_report(summaries: List[dict]) -> str:
    lines = ["", f"{'metres':>6}  {'grade':<10} {'exact':>7} {'word err':>9} {'missed':>7} {'unsure':>7} {'speech':>9} {'noise':>8} {'SNR':>6} {'voice':>6} {'wake':>6}"]
    f = lambda v, spec: format(v, spec) if v is not None else "-"          # noqa: E731
    for s in summaries:
        wake = f"{s['wake_hits']}/{s['wake_n']}" if s["wake_n"] else "-"
        voice = f(s["mean_score"], ".2f")
        lines.append(f"{s['distance']:>6g}  {s['grade']:<10} {s['exact']:>3}/{s['n']:<3} {s['mean_wer'] * 100:>8.1f}% {s['missed']:>7} {s['unsure']:>7} "
                     f"{f(s['speech_dbfs'], '.0f'):>9} {f(s['noise_dbfs'], '.0f'):>8} {f(s['snr_db'], '.0f'):>6} {voice:>6} {wake:>6}")
    r = reach(summaries)
    lines.append("")
    lines.append(f"Reliable reach: {r:g} m" if r is not None else "Reliable reach: not even the nearest distance tested was reliable")
    for t in advice(summaries):
        lines.append("  - " + t)
    lines.append("(speech and noise are dBFS; SNR is speech minus room noise at that distance; wake = lines containing Vicktor or Doom heard as a call)")
    return "\n".join(lines)
