#!/usr/bin/env python3
"""Hear the personas: python scripts/voice_demo.py [--persona vicktor|doom|both] [--save out_dir] [--no-play]"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.intelligence.personas import PERSONAS  # noqa: E402
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.text_to_speech import Speaker  # noqa: E402

LINES = {"vicktor": "Good evening. Vicktor online, all systems nominal. How may I help?",
         "doom": "Doom has arrived. Speak your request, and Doom shall answer."}

p = argparse.ArgumentParser()
p.add_argument("--persona", default="both", choices=["vicktor", "doom", "both"])
p.add_argument("--text"); p.add_argument("--save", help="directory to write <persona>.wav files")
p.add_argument("--no-play", action="store_true")
a = p.parse_args()
am = AudioManager()
sp = Speaker(am)
for key in (["vicktor", "doom"] if a.persona == "both" else [a.persona]):
    sp.set_persona(PERSONAS[key])
    text = a.text or LINES[key]
    if a.save:
        Path(a.save).mkdir(parents=True, exist_ok=True)
        voice, rate = sp._voice()
        y = sp.synth(text, voice, rate, sp.sr, **sp._fx())
        with wave.open(str(Path(a.save) / f"{key}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sp.sr)
            w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
        print("saved", key)
    if not a.no_play:
        print(f"[{key}] speaking on {am.output_device().name}: {text}")
        sp.say(text, block=True)
