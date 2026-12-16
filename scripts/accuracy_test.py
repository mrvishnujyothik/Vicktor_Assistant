#!/usr/bin/env python3
"""Repeatable recording test: does the microphone + transcription hear what you actually said, and nothing you did not?

  --say "Hello, Vicktor." --reps 20     you speak the phrase 20 times; each clip is saved with its reference text and scored
  --silence 20                          nobody speaks; counts how many clips turn into words (they must not)
  --files data/accuracy/<session>       re-score saved clips without a microphone (after changing settings)
  --device EMEET|"MacBook"|...          pick the input by name; default = the system default input

Each clip is transcribed twice: with the NEW pipeline (no priming prompt, acoustic checks, two models on short clips) and with an
approximation of the OLD one (long priming prompt, loose filter), so the effect of the change is measured on your own voice.
Recordings stay on this Mac in data/accuracy/ (git-ignored); `--purge` deletes the session afterwards."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from backend.voice.accuracy import pct, wer  # noqa: E402
from backend.voice.speech_to_text import VOCAB, WhisperSTT, audio_stats  # noqa: E402

SR = 16000
OUT = Path(__file__).resolve().parents[1] / "data" / "accuracy"


def pick_device(name):
    import sounddevice as sd
    if not name:
        return None
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            return i
    sys.exit(f"No input device matching {name!r}. Available inputs: " +
             ", ".join(d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0))


def record(seconds, device):
    import sounddevice as sd
    a = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32", device=device)
    sd.wait()
    return a[:, 0].copy()


def save(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def load(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32767


def trim(x, floor_db=-45.0):
    """Cut leading/trailing quiet so a 4 s recording window does not hand the recogniser seconds of room tone."""
    frame = 480
    n = len(x) // frame
    if n == 0:
        return x
    e = np.array([20 * math.log10(float(np.sqrt(np.mean(x[i * frame:(i + 1) * frame] ** 2))) + 1e-9) for i in range(n)])
    loud = np.where(e > floor_db)[0]
    if loud.size == 0:
        return x
    return x[max(0, (loud[0] - 3) * frame):min(len(x), (loud[-1] + 6) * frame)]


def score(stt_new, stt_old, clips):
    rows = []
    for name, audio, ref in clips:
        a = trim(audio) if ref else audio
        t0 = time.time(); new = stt_new.transcribe(a); t_new = time.time() - t0
        old = stt_old.transcribe(a)
        rows.append({"clip": name, "ref": ref, "new": new.text, "old": old.text, "new_q": new.quality, "conf": new.confidence,
                     "wer_new": wer(ref, new.text), "wer_old": wer(ref, old.text), "t": t_new,
                     "stats": audio_stats(audio), "reasons": list(new.reasons)})
    return rows


def report(rows, kind):
    print()
    for r in rows:
        mark = "ok  " if r["wer_new"] == 0 else "MISS"
        print(f"{mark} {r['clip']:12} said {r['ref']!r:26} new={r['new']!r:34} old={r['old']!r:34} "
              f"[{r['new_q']}, conf {r['conf']:.2f}, {r['stats']['rms_dbfs']} dBFS{', ' + '/'.join(r['reasons']) if r['reasons'] else ''}]")
    n = len(rows)
    if kind == "silence":
        fn = sum(1 for r in rows if r["new"].strip()); fo = sum(1 for r in rows if r["old"].strip())
        print(f"\nSILENCE: clips that became words  new pipeline {fn}/{n}   old setting {fo}/{n}   (target 0)")
    else:
        for tag in ("new", "old"):
            exact = sum(1 for r in rows if r[f"wer_{tag}"] == 0)
            print(f"SPEECH {tag.upper():3}: exact {exact}/{n}  mean word-error {np.mean([r['wer_' + tag] for r in rows]) * 100:.1f}%")
        low = sum(1 for r in rows if r["new_q"] == "low"); rej = sum(1 for r in rows if r["new_q"] == "rejected")
        print(f"new pipeline: {low} marked unsure (would ask 'did you mean'), {rej} rejected as not speech (missed speech)")
    t = [r["t"] for r in rows]
    print(f"transcription time p50 {pct(t, 50):.2f}s  p95 {pct(t, 95):.2f}s  p99 {pct(t, 99):.2f}s  (n={n})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--say"); ap.add_argument("--reps", type=int, default=20); ap.add_argument("--silence", type=int, default=0)
    ap.add_argument("--files"); ap.add_argument("--device"); ap.add_argument("--seconds", type=float, default=3.5)
    ap.add_argument("--model", default="base.en"); ap.add_argument("--purge", action="store_true")
    a = ap.parse_args()
    if not (a.say or a.silence or a.files):
        ap.error("give --say, --silence or --files")
    new = WhisperSTT(a.model)
    old = WhisperSTT(a.model, prompt=VOCAB, short_clip_s=0.0, th={"no_speech": 1.1, "logprob": -1.5, "compression": 99, "low": 0.0})
    for _ in range(60):                                   # the second model loads in the background
        if new.big is not None:
            break
        time.sleep(0.5)
    old.big = None
    session = Path(a.files) if a.files else OUT / time.strftime("%Y%m%d-%H%M%S")
    clips, kind = [], "speech"
    if a.files:
        meta = json.loads((session / "refs.json").read_text())
        kind = meta.get("kind", "speech")
        clips = [(k, load(session / k), v) for k, v in meta["clips"].items()]
    else:
        dev = pick_device(a.device)
        import sounddevice as sd
        print("Recording from:", sd.query_devices(dev if dev is not None else sd.default.device[0])["name"])
        session.mkdir(parents=True, exist_ok=True)
        refs = {}
        if a.silence:
            kind = "silence"
            print(f"Stay quiet. Recording {a.silence} clips of room sound...")
            for i in range(a.silence):
                x = record([1.0, 1.5, 2.0, 3.0][i % 4], dev)
                name = f"silence{i + 1:02d}.wav"; save(session / name, x); refs[name] = ""; clips.append((name, x, ""))
        else:
            print(f'Say "{a.say}" after each beep, {a.reps} times, at your normal volume and distance.')
            for i in range(a.reps):
                print(f"\n[{i + 1}/{a.reps}] get ready...", flush=True); time.sleep(0.8)
                print(">>> SPEAK NOW <<<", flush=True)
                subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"], check=False)      # an audible cue, played before recording starts
                x = record(a.seconds, dev)
                name = f"say{i + 1:02d}.wav"; save(session / name, x); refs[name] = a.say; clips.append((name, x, a.say))
        (session / "refs.json").write_text(json.dumps({"kind": kind, "clips": refs}, indent=1))
    rows = score(new, old, clips)
    report(rows, kind)
    (session / "results.json").write_text(json.dumps(rows, indent=1, default=float))
    print(f"\nclips + results saved in {session}")
    if a.purge and not a.files:
        shutil.rmtree(session)
        print("session deleted (--purge)")


if __name__ == "__main__":
    main()
