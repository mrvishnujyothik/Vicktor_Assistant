"""Phase 3 orchestrator: listen -> wake word -> reply -> speak, with follow-ups and barge-in."""
from __future__ import annotations

import re
import threading
import time
from typing import Callable, Optional

from .listener import Heard, Listener

STOP_WORDS = re.compile(r"^(stop|cancel|quiet|shut up|never ?mind|be quiet)\b")
SWITCH = re.compile(r"^(?:please )?(?:switch|change|go) (?:over )?to (?:the )?(?:(doom)|(vicktor|jarvis))(?: mode| voice)?\b")
SLEEP_WORDS = re.compile(r"\b(that'?s all|goodbye|good bye|go to sleep)\b")


class Assistant:
    def __init__(self, am, stt, vad, speaker, responder, match: Callable,
                 clock: Callable[[], float] = time.monotonic, log: Callable = print,
                 verifier=None):
        self.am, self.speaker, self.responder, self.match = am, speaker, responder, match
        self.clock, self.log = clock, log
        self.follow_window = float(am.config.get("follow_up_window_s", 8))
        self.barge_in = bool(am.config.get("barge_in", False))
        self.active_until = 0.0
        self._resume_at = 0.0
        self.persona_key = getattr(responder.persona, "key", None)
        self.listener = Listener(am, stt, vad, self.handle, match, muted=self._muted,
                                 on_speech_start=self._speech_started,
                                 verify=verifier.verify if verifier else None)
        self.gated = verifier is not None

    # Don't hear ourselves: mute while speaking (unless barge-in is on) plus a short tail.
    def _muted(self) -> bool:
        if self.speaker.is_speaking:
            self._resume_at = self.clock() + 0.5
            return not self.barge_in
        return self.clock() < self._resume_at

    def _speech_started(self) -> None:
        if self.barge_in and self.speaker.is_speaking:
            self.speaker.stop()
            self.log("(interrupted)")

    def set_persona(self, key: str) -> None:
        """Swap voice + wording + brain together (e.g. 'Doom' enhanced mode vs 'Vicktor')."""
        from backend.intelligence.personas import PERSONAS
        self.persona_key = key
        self.responder.set_persona(key)
        if hasattr(self.speaker, "set_persona"):
            self.speaker.set_persona(PERSONAS.get(key))
        self.log(f"[persona: {key}]")

    def handle(self, h: Heard) -> None:
        now = self.clock()
        in_conversation = now < self.active_until
        if h.woke:
            command = h.command
        elif in_conversation:
            command = h.text
        else:
            self.log(f"heard (ignored): {h.text!r}")
            return
        if self.gated and h.speaker is None:
            # Unknown / uncertain voice: ignore, except the harmless 'stop' (also for clips too short to verify).
            if not (STOP_WORDS.match(command.strip().lower()) and h.speaker_status in ("too_short", "uncertain")):
                self.log(f"voice not recognised ({h.speaker_status}, score {h.speaker_score}); ignoring: {h.text!r}")
                return
        if h.woke and h.persona and h.persona != self.persona_key:
            self.set_persona(h.persona)          # "Doom, ..." / "Vicktor, ..." picks the voice
        sw = SWITCH.match(command.strip().lower())
        if sw:
            self.set_persona("doom" if sw.group(1) else "vicktor")
            self.active_until = self.clock() + self.follow_window
            self._speak(self.responder.phrase("ready", "Ready."))
            return
        self.log(f"you ({h.speaker or 'unverified'}): {command or '(wake word only)'}")
        if STOP_WORDS.match(command.strip().lower()):
            self.speaker.stop()
            self.active_until = 0.0
            return
        if SLEEP_WORDS.search(command.lower()):
            self.active_until = 0.0
            self._speak(self.responder.phrase("sleep", "Okay. Say Vicktor when you need me."))
            return
        answer = self.responder.reply(command)
        self.log(f"vicktor: {answer}")
        self._speak(answer)
        self.active_until = self.clock() + self.follow_window

    def _speak(self, text: str) -> None:
        self.speaker.say(text, block=False)
        self._resume_at = self.clock() + 0.5

    def run(self) -> None:
        self.listener.run()

    def stop(self) -> None:
        self.listener.stop()
        self.speaker.stop()
