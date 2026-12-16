#!/usr/bin/env python3
"""Real, per-device audio verification (no mocks): every microphone is recorded from, every speaker is played to, and a
microphone in the room listens to check the speaker was actually audible. Also forces a real PortAudio failure to
exercise speaker failover, and measures first-audio time per speaker.   Usage: scripts/audio_check.py [--latency]"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.util import safe_subprocess  # noqa: E402

safe_subprocess.install()      # no fork(): avoids the libomp/PyTorch atfork crash on macOS
import numpy as np  # noqa: E402

from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.text_to_speech import Speaker  # noqa: E402


def db(x) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    return round(20 * float(np.log10(max(float(np.sqrt(np.mean(x ** 2))), 1e-9))), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", action="store_true", help="also measure first-audio time on every speaker (speaks short phrases)")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp()) / "prefs.json"
    am = AudioManager(prefs_path=tmp)
    am.config.update(audio_mode="auto", input_device=None, output_device=None, preferred_devices=[])
    devs = am.list_devices()
    ins, outs = [d for d in devs if d.is_input], [d for d in devs if d.is_output]
    print("Devices:", ", ".join(f"{d.name} [{d.transport}{' in' if d.is_input else ''}{' out' if d.is_output else ''}]" for d in devs))
    listener = am.input_device()
    print("\n== microphones (record 1.5 s each)")
    for d in ins:
        r = am.test_input(d)
        print(f"  {d.name:28} {d.transport:10} capture={'OK' if r['ok'] else 'FAILED'}  level={r.get('level_dbfs')} dBFS  {r.get('error', '')}")
    print(f"\n== speakers (chime played; {listener.name if listener else 'no mic'} listens for it through one already-open stream)")
    for d in outs:
        base = heard = None
        r = {"ok": False, "error": "no test"}
        if listener:
            import queue as _q
            qq: "_q.Queue" = _q.Queue()
            with am._sd.InputStream(device=listener.index, samplerate=16000, channels=1, dtype="float32", callback=lambda i, f, t, s: qq.put(i.copy())):
                time.sleep(1.0)                                   # warm-up: the first moments of a stream are zeros
                while not qq.empty():
                    qq.get()
                time.sleep(0.7)
                base = db(np.concatenate([qq.get() for _ in range(qq.qsize())]))
                while not qq.empty():
                    qq.get()
                r = am.test_output(d)
                time.sleep(0.2)
                heard = db(np.concatenate([qq.get() for _ in range(qq.qsize())]))
        else:
            r = am.test_output(d)
        verdict = "playback accepted" if r["ok"] else f"FAILED ({r.get('error')})"
        if listener and r["ok"]:
            verdict += f"; microphone level {base} -> {heard} dBFS ({'AUDIBLE to the mic' if heard - base >= 6 else 'NOT picked up by the mic (out of its range, or its own echo cancellation removed it)'})"
        print(f"  {d.name:28} {d.transport:10} {verdict}")
    print("\n== failover (real PortAudio failure: first candidate is a device that does not exist)")
    sp = Speaker(am)
    sp.set_persona(None)
    good = am.output_candidates()
    ghost = type(good[0])(99, "Ghost Speaker", 0, 2, 48000.0, "bluetooth")
    real = am.output_candidates
    am.output_candidates = lambda: [ghost] + [d for d in real()]
    got = []
    sp.on_unspoken = got.append
    sp.say_stream(iter(["Failover check."]), block=True)
    am.output_candidates = real
    ev = [e for e in am.events if e["kind"] in ("fallback", "output_active", "output_failed")]
    print("  events:", [(e["kind"], e.get("failed"), e.get("to") or e.get("name")) for e in ev], "| unspoken:", got)
    ok = any(e["kind"] == "fallback" for e in ev) and any(e["kind"] == "output_active" for e in ev) and not got
    print("  RESULT:", "PASSED: it fell back to a real speaker and spoke" if ok else "FAILED")
    if a.latency:
        print("\n== first audible sound per speaker (text -> synthesis -> speaker), 6 short phrases each")
        phrases = ["It is three oh five.", "Certainly. Opening Safari.", "Good question. DNS maps names to numbers.", "Done.", "Yes, Master Vishnu?", "Volume set to thirty."]
        for d in outs:
            am.set_selection("manual", None, d.name)
            times, t0 = [], [0.0]
            sp = Speaker(am)
            sp.set_persona(None)
            sp.on_speaking = lambda on: times.append(time.perf_counter() - t0[0]) if on else None
            sp.synth("warm up", None, 185, 44100)
            for ph in phrases:
                t0[0] = time.perf_counter(); n = len(times)
                sp.say_stream(iter([ph]), block=True)
                if len(times) == n:
                    times.append(float("nan"))
            t = np.array([x for x in times if x == x])
            print(f"  {d.name:28} {d.transport:10} p50 {np.percentile(t, 50) * 1000:.0f} ms  p95 {np.percentile(t, 95) * 1000:.0f} ms  worst {t.max() * 1000:.0f} ms  (n={t.size})" if t.size else f"  {d.name}: no audio started")


if __name__ == "__main__":
    main()
