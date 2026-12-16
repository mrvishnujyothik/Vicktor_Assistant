"""Phase 3 orchestrator: listen -> wake word -> reply -> speak, with follow-ups and barge-in."""
from __future__ import annotations

import re
import threading
import time
from typing import Callable, Optional

from backend.automation.intents import CONFIRM, NO, YES, parse as parse_action
from .listener import Heard, Listener

STOP_WORDS = re.compile(r"^(stop|cancel|quiet|shut up|never ?mind|be quiet)\b")
SWITCH = re.compile(r"^(?:please )?(?:switch|change|go) (?:over )?to (?:the )?(?:(doom)|(vicktor|jarvis))(?: mode| voice)?\b")
QUIET_WORDS = re.compile(r"(\bdon'?t (talk|speak|say anything|respond|answer)|\bdo not (talk|speak|respond|answer)|\bstay (quiet|silent)|"
                         r"\b(be|go) (quiet|silent)\b.*\buntil|\buntil i call|\bmute yourself|\bsilent mode)")
SLEEP_WORDS = re.compile(r"\b(that'?s all|goodbye|good bye|go to sleep)\b")


class Assistant:
    def __init__(self, am, stt, vad, speaker, responder, match: Callable,
                 clock: Callable[[], float] = time.monotonic, log: Callable = print,
                 verifier=None, automation=None, audit=None):
        self.am, self.speaker, self.responder, self.match = am, speaker, responder, match
        self.clock, self.log = clock, log
        # Continuous mode: once woken, keep answering until you say "stop" (or sit idle for a long while).
        self.continuous = bool(am.config.get("continuous", True))
        self.follow_window = (float(am.config.get("idle_timeout_min", 30)) * 60 if self.continuous
                              else float(am.config.get("follow_up_window_s", 8)))
        self.barge_in = bool(am.config.get("barge_in", False))
        self.active_until = (clock() + self.follow_window) if (self.continuous and am.config.get("start_active", True)) else 0.0
        self._resume_at = 0.0
        self.persona_key = getattr(responder.persona, "key", None)
        self.listener = Listener(am, stt, vad, self.handle, match, muted=self._muted,
                                 on_speech_start=self._speech_started,
                                 verify=verifier.verify if verifier else None)
        self.gated = verifier is not None
        self.automation, self.audit = automation, audit
        self.pending = None            # (Action, expires_at) awaiting a spoken yes/no
        self._last_denied = -1e9
        if automation is not None and getattr(automation, "on_stop", None) is None:
            automation.on_stop = self.emergency_stop
        if automation is not None and getattr(automation, "notify", None) is None:
            automation.notify = self._notify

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
                if self.audit:
                    self.audit.write("denied", status=h.speaker_status, score=h.speaker_score, heard=h.text)
                if h.woke and h.speaker_status == "unknown" and now - self._last_denied > 30:
                    self._last_denied = now
                    self._speak(self.responder.phrase("denied", "I don't recognise that voice."))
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
        if self.pending and now < self.pending[1]:
            act, _ = self.pending
            self.pending = None
            if YES.match(command.strip().lower()):
                self._run(act, h)
                return
            if NO.match(command.strip().lower()):
                self._speak(self.responder.phrase("cancelled", "Cancelled."))
                if self.audit:
                    self.audit.write("cancelled", kind=act.kind, speaker=h.speaker)
                return
        self.pending = None
        if STOP_WORDS.match(command.strip().lower()):
            self.speaker.stop()
            was_active = self.active_until > now
            self.active_until = 0.0
            if was_active:
                self._speak(self.responder.phrase("sleep", "Standing by."))
            return
        if SLEEP_WORDS.search(command.lower()):
            self.active_until = 0.0
            self._speak(self.responder.phrase("sleep", "Okay. Say Vicktor when you need me."))
            return
        if QUIET_WORDS.search(command.lower()):                 # silent standby until you say a wake name
            self.speaker.stop()
            self.active_until = 0.0
            self.pending = None
            self.log("(standing by silently until called)")
            if self.audit:
                self.audit.write("quiet", speaker=h.speaker)
            return
        act = parse_action(command) if self.automation else None
        if act is not None:
            if act.risk == CONFIRM:
                self.pending = (act, now + 15)
                self.active_until = now + 15
                self._speak(self.responder.phrase("confirm", "Shall I {what}?", what=act.describe))
                if self.audit:
                    self.audit.write("confirm_requested", kind=act.kind, params=act.params, speaker=h.speaker)
            else:
                self._run(act, h)
            return
        answer = self.responder.reply(command)
        self.log(f"vicktor: {answer}")
        self._speak(answer)
        self.active_until = self.clock() + self.follow_window

    def _run(self, act, h) -> None:
        result = self.automation.execute(act)
        self.log(f"action: {act.kind} {act.params} -> {result}")
        if self.audit:
            self.audit.write("action", kind=act.kind, params=act.params, risk=act.risk,
                             speaker=h.speaker, persona=self.persona_key, result=result)
        if result:
            self._speak(f"{self.responder.phrase('ack', 'Done.')} {result}")
        self.active_until = self.clock() + self.follow_window

    def _notify(self, text: str) -> None:
        """A background job (coding agent) finished: tell the user, in the current persona."""
        self.log(f"agent: {text}")
        if self.audit:
            self.audit.write("agent_done", summary=text)
        self._speak(f"{self.responder.phrase('ack', 'Done.')} {text}")

    def emergency_stop(self) -> None:
        self.speaker.stop()
        self.pending = None
        self.active_until = 0.0

    def _speak(self, text: str) -> None:
        self.speaker.say(text, block=False)
        self._resume_at = self.clock() + 0.5

    def run(self) -> None:
        self.listener.run()

    def stop(self) -> None:
        self.listener.stop()
        self.speaker.stop()
