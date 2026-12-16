#!/usr/bin/env python3
"""Vicktor Phase 1 CLI: python scripts/diagnostics.py [--list] [--no-tone] [--watch]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.diagnostics import run_diagnostics  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true", help="list audio devices and exit")
    p.add_argument("--no-tone", action="store_true", help="skip speaker/echo tests (silent)")
    p.add_argument("--watch", action="store_true", help="print device connect/disconnect events")
    p.add_argument("--seconds", type=float, default=2.0)
    a = p.parse_args()
    am = AudioManager()
    if a.list:
        for d in am.list_devices():
            print(f"#{d.index:<2} in={d.max_input} out={d.max_output} {d.default_samplerate:.0f}Hz  [{d.transport}]  {d.name}")
        return 0
    if a.watch:
        import time
        print("Watching for device changes (Ctrl+C to stop)...")
        am.watch(lambda names: print("DEVICES CHANGED:", names))
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return 0
    rep = run_diagnostics(am, mic_seconds=a.seconds, play_tone=not a.no_tone, loopback=not a.no_tone)
    print(rep.render())
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
