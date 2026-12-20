#!/usr/bin/env python3
"""How far away can you stand? Reads fixed lines at each distance and reports, per distance, the word error, missed speech,
speech level against room noise, voice match and wake-word hits.

  .venv/bin/python scripts/distance_test.py                         1, 3 and 5 metres, 8 lines each
  .venv/bin/python scripts/distance_test.py --distances 2 4 6 --reps 10 --device EMEET
  .venv/bin/python scripts/distance_test.py --files data/distance/<session>      re-score saved clips (after changing a setting)

At each distance it tells you aloud where to stand, gives you --walk-s seconds to get there, records a couple of seconds of room tone,
then asks for each line after a ping. Nothing leaves the Mac; clips stay in data/distance/ (git-ignored); --purge deletes the session."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.voice.accuracy import wer  # noqa: E402
from backend.voice.distance import LINES, format_report, summarise  # noqa: E402
from backend.voice.speech_to_text import WhisperSTT, audio_stats  # noqa: E402
from backend.voice.wake_word import match_persona  # noqa: E402
from scripts.accuracy_test import load, pick_device, record, save, trim  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "distance"


def say(text):
    subprocess.run(["say", text], check=False)


def verifier():
    """The enrolled voice, if there is one; the test still runs without it."""
    try:
        from backend.security.secrets_manager import get_fernet
        from backend.voice.speaker_identity import ProfileStore, SpeakerEncoder, SpeakerVerifier
        prof = ProfileStore(get_fernet()).load("owner")
        return SpeakerVerifier(SpeakerEncoder(), [prof], 0.40) if prof else None
    except Exception as e:                                   # noqa: BLE001
        print(f"(voice match skipped: {type(e).__name__})")
        return None


def score_clip(stt, ver, audio, ref, d):
    a = trim(audio)
    r = stt.transcribe(a)
    row = {"distance": d, "ref": ref, "text": r.text, "wer": wer(ref, r.text), "quality": r.quality, "conf": r.confidence,
           "speech_dbfs": audio_stats(a)["rms_dbfs"], "expects_wake": ("vicktor" in ref.lower() or "doom" in ref.lower()),
           "woke": match_persona(r.text) is not None}
    if ver is not None:
        v = ver.verify(a)
        row["score"], row["status"] = round(float(v.score), 3), v.status
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distances", type=float, nargs="+", default=[1, 3, 5])
    ap.add_argument("--reps", type=int, default=8, help="lines per distance")
    ap.add_argument("--device"); ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--walk-s", type=float, default=12.0, help="time to walk to the next distance")
    ap.add_argument("--model", default="base.en"); ap.add_argument("--files"); ap.add_argument("--purge", action="store_true")
    a = ap.parse_args()
    stt = WhisperSTT(a.model)
    for _ in range(60):
        if stt.big is not None:
            break
        time.sleep(0.5)
    ver = verifier()
    rows, noise = [], {}
    if a.files:
        session = Path(a.files)
        meta = json.loads((session / "refs.json").read_text())
        noise_raw = {float(k): v for k, v in meta["noise"].items()}
        for name, info in meta["clips"].items():
            rows.append(score_clip(stt, ver, load(session / name), info["ref"], info["distance"]))
        noise = noise_raw
    else:
        dev = pick_device(a.device)
        import sounddevice as sd
        print("Recording from:", sd.query_devices(dev if dev is not None else sd.default.device[0])["name"])
        session = OUT / time.strftime("%Y%m%d-%H%M%S"); session.mkdir(parents=True, exist_ok=True)
        meta = {"clips": {}, "noise": {}}
        for d in a.distances:
            msg = f"Stand {d:g} metres from the microphone, facing it. You have {a.walk_s:g} seconds."
            print("\n" + msg); say(msg); time.sleep(a.walk_s)
            print("Stay quiet for the room tone..."); say("Quiet please.")
            x = record(2.5, dev)
            noise[d] = audio_stats(x)["rms_dbfs"]; meta["noise"][str(d)] = noise[d]; save(session / f"noise_{d:g}m.wav", x)
            print(f'Now say each line after the ping, at your normal speaking volume, {a.reps} lines.')
            for i in range(a.reps):
                ref = LINES[i % len(LINES)]
                print(f"[{d:g} m  {i + 1}/{a.reps}] say: {ref}", flush=True)
                subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"], check=False)
                x = record(a.seconds, dev)
                name = f"d{d:g}_{i + 1:02d}.wav"; save(session / name, x)
                meta["clips"][name] = {"ref": ref, "distance": d}
                rows.append(score_clip(stt, ver, x, ref, d))
        (session / "refs.json").write_text(json.dumps(meta, indent=1))
    summaries = summarise(rows, noise)
    print(format_report(summaries))
    (session / "results.json").write_text(json.dumps({"rows": rows, "summary": summaries}, indent=1, default=float))
    print(f"\nSaved in {session}")
    if a.purge and not a.files:
        shutil.rmtree(session)
        print("Session deleted (--purge).")


if __name__ == "__main__":
    main()
