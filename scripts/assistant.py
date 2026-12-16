#!/usr/bin/env python3
"""Vicktor Phase 3: talk to it. Say 'Vicktor, what time is it?'  Ctrl+C to quit."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.intelligence.response_generator import Responder, load_env  # noqa: E402
from backend.automation.agent_runner import AgentRunner  # noqa: E402
from backend.automation.mac_controller import MacController  # noqa: E402
from backend.security.audit_logger import AuditLog  # noqa: E402
from backend.voice.assistant import Assistant  # noqa: E402
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.security.secrets_manager import get_fernet  # noqa: E402
from backend.voice.speaker_identity import ProfileStore, SpeakerEncoder, SpeakerVerifier  # noqa: E402
from backend.voice.speech_to_text import WhisperSTT  # noqa: E402
from backend.voice.text_to_speech import Speaker  # noqa: E402
from backend.voice.vad import SileroVAD  # noqa: E402
from backend.intelligence.personas import PERSONAS
from backend.voice.wake_word import match_persona  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="base.en", help="Whisper model")
    p.add_argument("--barge-in", action="store_true", help="let speech interrupt Vicktor")
    p.add_argument("--no-automation", action="store_true", help="conversation only; no Mac control")
    p.add_argument("--no-voice-gate", action="store_true", help="skip speaker verification")
    a = p.parse_args()
    load_env()
    am = AudioManager()
    if a.barge_in:
        am.config["barge_in"] = True
    start = am.config.get("default_persona", "vicktor")
    resp = Responder(am.config.get("claude_model", "claude-haiku-5-5"), persona=start,
                     persona_models={"doom": am.config["doom_model"]} if am.config.get("doom_model") else None,
                     address_as=am.config.get("address_as"), brain=am.config.get("brain", "auto"))
    print(f"Mic: {am.input_device().name} | Speaker: {am.output_device().name} | "
          f"Brain: {resp.brain_name if resp.uses_claude else 'local rules only (log in to Claude Code or set ANTHROPIC_API_KEY)'}")
    root = Path(__file__).resolve().parents[1]
    mac = MacController(projects={"vicktor": str(root), **(am.config.get("projects") or {})}, agent=AgentRunner())
    speaker = Speaker(am)
    speaker.set_persona(PERSONAS[start])
    speaker.warm(PERSONAS.values())        # pre-load both voices: switching Vicktor <-> Doom is instant
    speaker.set_persona(PERSONAS[start])
    verifier = None
    prof = ProfileStore(get_fernet()).load(am.config.get("speaker_profile", "owner"))
    if prof and am.config.get("speaker_gate", True) and not a.no_voice_gate:
        verifier = SpeakerVerifier(SpeakerEncoder(), [prof], float(am.config.get("speaker_threshold", 0.45)))
        print(f"Voice gate ON: only '{prof.name}' can command Vicktor.")
    else:
        print("Voice gate OFF (no enrolled profile - run scripts/enroll.py).")
    asst = Assistant(am, WhisperSTT(a.model), SileroVAD(), speaker, resp, match_persona, verifier=verifier,
                     automation=None if a.no_automation else mac, audit=AuditLog())
    asst.speaker.say(resp.phrase("ready", "Vicktor is ready."))
    print("Ready. 'Vicktor, ...' = Jarvis-style voice | 'Doom, ...' = enhanced assistant, Doom voice")
    try:
        asst.run()
    except KeyboardInterrupt:
        asst.stop()


if __name__ == "__main__":
    main()
