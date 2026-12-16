#!/usr/bin/env python3
"""Tune a persona's voice by ear.

  voice_tuner.py --variants                 hear six labelled Doom variants (A-F), pick one with --pick
  voice_tuner.py --pick "B deeper + heavier"  save that variant, then play it
  voice_tuner.py --apply deeper slower      apply adjustments to the saved voice, save, play
  voice_tuner.py --reset                    forget tuning, back to the built-in voice
  voice_tuner.py                            interactive: type deeper/higher/slower/faster/heavier/lighter/
                                            metal+/metal-/reverb+/reverb-/clearer/softer, 'play', 'save', 'reset', 'quit'
Options: --persona doom|vicktor  --text "line to speak"  --no-play
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.intelligence.personas import PERSONAS  # noqa: E402
from backend.voice import voice_tuning as vt  # noqa: E402
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.text_to_speech import Speaker  # noqa: E402

LINE = "Doom has arrived. You will answer to me, and I shall answer you. Speak your request."


def show(key):
    t = vt.load_tuning(key)
    print(f"[{key}] saved tuning: {t or 'none (built-in voice)'}")


def play(sp, text):
    sp.say(text, block=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--persona", default="doom", choices=list(PERSONAS))
    p.add_argument("--variants", action="store_true")
    p.add_argument("--pick")
    p.add_argument("--apply", nargs="+", metavar="CMD")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--text", default=LINE)
    p.add_argument("--no-play", action="store_true")
    a = p.parse_args()
    key, persona = a.persona, PERSONAS[a.persona]
    sp = Speaker(AudioManager())
    sp.set_persona(persona)
    base = {"rate": persona.rate}

    if a.reset:
        vt.save_tuning(key, {}); print("Reset."); return
    if a.variants:
        saved = vt.load_tuning(key)
        for name, tun in vt.PRESETS.items():
            vt.save_tuning(key, tun)                       # Speaker reads tuning from disk
            print(f"\n== {name} ==", flush=True)
            subprocess.run(["say", f"Variant {name[0]}"], check=False)
            play(sp, a.text)
        vt.save_tuning(key, saved)                          # restore what you had
        print('\nPick one:  scripts/voice_tuner.py --pick "B deeper + heavier"'); return
    if a.pick:
        match = [n for n in vt.PRESETS if n == a.pick or n.startswith(a.pick)]
        if len(match) != 1:
            sys.exit(f"Unknown/ambiguous preset {a.pick!r}. Options: {list(vt.PRESETS)}")
        vt.save_tuning(key, vt.PRESETS[match[0]]); print("Saved", match[0]); show(key)
        if not a.no_play: play(sp, a.text)
        return
    if a.apply:
        t = vt.load_tuning(key)
        for c in a.apply:
            t = vt.apply_command(t, c, base)
        vt.save_tuning(key, t); show(key)
        if not a.no_play: play(sp, a.text)
        return

    t = vt.load_tuning(key)
    print(__doc__); show(key)
    while True:
        try:
            cmd = input("tune> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print(); return
        if cmd in ("q", "quit", "exit"):
            return
        if cmd == "play":
            play(sp, a.text); continue
        if cmd == "reset":
            t = {}; vt.save_tuning(key, t); print("Reset."); play(sp, a.text); continue
        if cmd == "save":
            vt.save_tuning(key, t); print("Saved."); continue
        try:
            t = vt.apply_command(t, cmd, base)
        except ValueError as e:
            print(e); continue
        vt.save_tuning(key, t)                              # Speaker reads from disk; keeps it simple
        print(t); play(sp, a.text)


if __name__ == "__main__":
    main()
