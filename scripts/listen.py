#!/usr/bin/env python3
"""Phase 2 live demo: say 'Vicktor, ...' into the EMEET. Ctrl+C to stop."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.listener import Listener  # noqa: E402
from backend.voice.speech_to_text import WhisperSTT  # noqa: E402
from backend.voice.vad import EnergyVAD, SileroVAD  # noqa: E402
from backend.voice.wake_word import match_wake_word  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="base.en")
    p.add_argument("--energy-vad", action="store_true")
    p.add_argument("--input", help="input device name/index (default: config / system default)")
    a = p.parse_args()
    am = AudioManager()
    if a.input:
        am.config["input_device"] = int(a.input) if a.input.isdigit() else a.input
    print("Mic:", am.input_device().name, "| loading models...")
    stt = WhisperSTT(a.model)
    vad = EnergyVAD() if a.energy_vad else SileroVAD()

    def show(h):
        tag = f"WAKE ({h.score}) -> command: {h.command!r}" if h.woke else "ignored (no wake word)"
        print(f"heard: {h.text!r}  [{tag}]  stt={h.stt_seconds:.2f}s", flush=True)

    print("Listening. Say: 'Vicktor, open Claude Code'")
    try:
        Listener(am, stt, vad, show, match_wake_word).run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
