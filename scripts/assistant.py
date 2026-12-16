#!/usr/bin/env python3
"""Vicktor Phase 3: talk to it. Say 'Vicktor, what time is it?'  Ctrl+C to quit."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.intelligence.response_generator import Responder, load_env  # noqa: E402
from backend.voice.assistant import Assistant  # noqa: E402
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.speech_to_text import WhisperSTT  # noqa: E402
from backend.voice.text_to_speech import Speaker  # noqa: E402
from backend.voice.vad import SileroVAD  # noqa: E402
from backend.voice.wake_word import match_wake_word  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="base.en", help="Whisper model")
    p.add_argument("--barge-in", action="store_true", help="let speech interrupt Vicktor")
    a = p.parse_args()
    load_env()
    am = AudioManager()
    if a.barge_in:
        am.config["barge_in"] = True
    resp = Responder(am.config.get("claude_model", "claude-haiku-5-5"))
    print(f"Mic: {am.input_device().name} | Speaker: {am.output_device().name} | "
          f"Brain: {'Claude' if resp.uses_claude else 'local rules (set ANTHROPIC_API_KEY in .env for Claude)'}")
    asst = Assistant(am, WhisperSTT(a.model), SileroVAD(), Speaker(am), resp, match_wake_word)
    asst.speaker.say("Vicktor is ready.")
    print("Ready. Say: 'Vicktor, what time is it?'")
    try:
        asst.run()
    except KeyboardInterrupt:
        asst.stop()


if __name__ == "__main__":
    main()
