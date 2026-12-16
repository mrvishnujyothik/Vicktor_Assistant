#!/usr/bin/env python3
"""Hear the configured voice: python scripts/voice_demo.py ["text"] [--save out.wav] [--no-play]"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.text_to_speech import Speaker  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("text", nargs="?", default="I am Vicktor. Doom does not ask twice. What is your command?")
p.add_argument("--save"); p.add_argument("--no-play", action="store_true")
a = p.parse_args()
am = AudioManager()
sp = Speaker(am)
fx = sp._fx()
if a.save:
    y = sp.synth(a.text, am.config.get("tts_voice"), int(am.config.get("tts_rate_wpm", 185)), sp.sr, **fx)
    with wave.open(a.save, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sp.sr)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    print("saved", a.save)
if not a.no_play:
    print("Speaking on", am.output_device().name)
    sp.say(a.text, block=True)
