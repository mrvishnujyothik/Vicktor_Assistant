#!/usr/bin/env python3
"""Long-conversation latency benchmark (no microphone needed).

A synthetic 'you' (macOS `say`) speaks a scripted multi-turn conversation with Vicktor and Doom. Everything
downstream is the real pipeline: Whisper STT -> wake/persona -> real Claude (your subscription) -> Piper voices ->
playback (to a silent stand-in for the speaker, with timestamps). It prints, per turn, where the time went:

  stt     end of your speech -> transcript ready
  think   transcript -> first sentence of the answer exists
  voice   first sentence exists -> first audio sample is written to the speaker
  total   end of your speech -> first audio (what you feel as 'delay')

Usage: .venv/bin/python scripts/convo_bench.py [--quick] [--no-claude]"""
import argparse
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from backend.util import safe_subprocess  # noqa: E402

safe_subprocess.install()
from backend.intelligence.personas import PERSONAS  # noqa: E402
from backend.intelligence.response_generator import Responder, load_env  # noqa: E402
from backend.voice.assistant import Assistant  # noqa: E402
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.speech_to_text import WhisperSTT  # noqa: E402
from backend.voice.text_to_speech import Speaker  # noqa: E402
from backend.voice.wake_word import match_persona  # noqa: E402

SCRIPT = [
    ("Samantha", "Hello Vicktor, how are you today?"),
    ("Samantha", "What time is it?"),
    ("Samantha", "Explain how a VPN works in a few sentences."),
    ("Samantha", "And what is the difference between a VPN and a proxy?"),
    ("Samantha", "Give me three tips to stay focused while studying for VAPT."),
    ("Samantha", "Switch to Doom."),
    ("Samantha", "Doom, explain how SQL injection works and how to prevent it."),
    ("Samantha", "What about cross site scripting? Is it similar?"),
    ("Samantha", "Which one should I learn first as a beginner?"),
    ("Samantha", "Switch to Vicktor and tell me a short joke."),
    ("Samantha", "I have been thinking about my learning plan for the next month and I want to focus on web application "
                 "security first then move on to network penetration testing so what order should I follow"),
    ("Samantha", "Thank you, that is helpful."),
]


def speak(voice, text):
    with tempfile.TemporaryDirectory() as d:
        path = d + "/s.wav"
        subprocess.run(["say", "-v", voice, "-o", path, "--data-format=LEI16@16000", text], check=True)
        with wave.open(path) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768


class QuietOut:
    """Stand-in for the speaker that records when sound would first come out."""
    first_write = None

    def __init__(self, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def write(self, x):
        if QuietOut.first_write is None:
            QuietOut.first_write = time.time()
    def abort(self): pass
    def stop(self): pass


class FakeSD:
    OutputStream = QuietOut
    def __init__(self):
        self.devs = [{"name": "EMEET OfficeCore M1A", "max_input_channels": 1, "max_output_channels": 2, "default_samplerate": 16000}]
        self.default = type("D", (), {"device": (0, 0)})()
    def query_devices(self, *a, **k): return self.devs
    def stop(self): pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="first 6 turns only")
    ap.add_argument("--oneshot", action="store_true", help="old behaviour: a new Claude process per answer")
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--lean", action="store_true", help="A/B: drop the conversation note and style instructions from the prompts")
    a = ap.parse_args()
    load_env()
    if a.lean:
        from backend.intelligence.conversation import STYLE_NOTE
        for p_ in PERSONAS.values():
            object.__setattr__(p_, "system", p_.system.replace(STYLE_NOTE, ""))
    am = AudioManager({"preferred_devices": [], "follow_system_default": True, "sample_rate": 16000, "strict_activation": False,
                       "merge_window_s": 1.0, "filler_delay_s": 99,   # off here, so TOTAL is the first real word, not "One moment"
                        "barge_confirm_s": 0.3, "address_as": "Master Vishnu"},
                      FakeSD(), transports=lambda: {})
    am.input_device = lambda: am.list_devices()[0]
    am.output_device = lambda: am.list_devices()[0]
    resp = Responder("claude-haiku-5-5", persona="vicktor", address_as="Master Vishnu", brain="auto", persistent=not a.oneshot)
    resp.warm()
    speaker = Speaker(am)
    stt = WhisperSTT(a.model)
    print(f"brain: {resp.brain_name if resp.uses_claude else 'local only'}", flush=True)
    t = time.time()
    speaker.warm(PERSONAS.values()); speaker.set_persona(PERSONAS["vicktor"])
    stt.transcribe(speak("Samantha", "warm up")); time.sleep(0 if a.oneshot else 8); print(f"warm-up {time.time()-t:.1f}s (Claude processes primed: {not a.oneshot})", flush=True)
    asst = Assistant(am, stt, None, speaker, resp, match_persona, log=lambda *x: None)
    asst.set_persona("vicktor")
    if a.lean:
        asst.conv.note = lambda text: ""

    marks = {}
    orig_handle = asst.handle
    def handle(h):
        marks["heard"] = time.time(); marks["text"] = h.text
        return orig_handle(h)
    asst.handle = handle
    asst.listener.on_heard = handle          # the listener captured the original bound method
    orig_stream = resp.reply_stream
    def stream(text):
        for s in orig_stream(text):
            marks.setdefault("first_sentence", time.time())
            marks.setdefault("sentences", []).append(s)
            yield s
    resp.reply_stream = stream
    orig_reply = resp.reply
    def reply(text):
        r = orig_reply(text); marks.setdefault("first_sentence", time.time()); marks.setdefault("sentences", []).append(r); return r
    resp.reply = reply

    rows = []
    turns = SCRIPT[:6] if a.quick else SCRIPT
    for i, (voice, line) in enumerate(turns, 1):
        audio = speak(voice, line)
        marks.clear(); QuietOut.first_write = None
        asst.persona_key
        t_end = time.time()                                   # the moment your speech ends (VAD adds endpointing on top)
        asst.listener.process_audio(audio)
        deadline = time.time() + 40
        while time.time() < deadline:                         # wait for the answer to finish playing
            th = getattr(speaker, "_thread", None)
            if (th is None or not th.is_alive()) and not asst._inflight and not asst._timer:
                break
            time.sleep(0.05)
        time.sleep(0.2)
        heard = marks.get("heard"); fs = marks.get("first_sentence"); fw = QuietOut.first_write
        row = dict(i=i, persona=asst.persona_key, text=line[:46], heard_as=(marks.get("text") or "")[:46],
                   stt=(heard - t_end) if heard else None,
                   think=(fs - heard) if (fs and heard) else None,
                   voice=(fw - fs) if (fw and fs) else None,
                   total=(fw - t_end) if fw else None, sentences=len(marks.get("sentences", [])))
        rows.append(row)
        f = lambda v: "  —  " if v is None else f"{v:5.2f}"
        print(f"{i:2d} {row['persona']:7s} stt {f(row['stt'])}  think {f(row['think'])}  voice {f(row['voice'])}  "
              f"TOTAL {f(row['total'])}s  | {row['text']!r} -> {row['heard_as']!r}", flush=True)

    ok = [r for r in rows if r["total"] is not None]
    if ok:
        tot = [r["total"] for r in ok]
        print(f"\nTOTAL delay (+0.45s endpointing in real use): median {statistics.median(tot):.2f}s  mean {statistics.mean(tot):.2f}s  "
              f"worst {max(tot):.2f}s over {len(ok)} turns")
        for k in ("stt", "think", "voice"):
            v = [r[k] for r in ok if r[k] is not None]
            if v: print(f"  {k:6s} median {statistics.median(v):.2f}s  worst {max(v):.2f}s")
        miss = [r for r in rows if r["total"] is None]
        if miss: print(f"  no audio in {len(miss)} turn(s): {[r['i'] for r in miss]}")


if __name__ == "__main__":
    main()
