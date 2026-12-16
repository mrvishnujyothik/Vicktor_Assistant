"""Phase 3 orchestrator: listen -> wake word -> reply -> speak, with follow-ups and barge-in."""
from __future__ import annotations

import queue
import re
import threading
import time
from typing import Callable, Optional

from backend.automation.intents import CONFIRM, NO, YES, parse as parse_action
from .listener import Heard, Listener

STOP_WORDS = re.compile(r"^(stop|cancel|quiet|shut up|never ?mind|be quiet)\b")
_NAME = r"(doom|doctor doom|dr doom|vicktor|victor|viktor|jarvis)"
SWITCH = re.compile(r"^(?:please )?(?:(?:switch|change|go|hand me over|hand over) (?:over )?to|let me (?:talk|speak) (?:to|with)|"
                    r"i (?:want|need) to (?:talk|speak) (?:to|with)|put on|bring (?:in|up)|get me|call(?: in)?|activate) "
                    r"(?:the )?" + _NAME + r"(?: mode| voice)?\b\s*(.*)$")
TRAILING = re.compile(r"(\b(and|so|but|because|then|also|or|like|um|uh|well|plus|if|when|that|which|to|with|the|a|my|i)\s*)$")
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
        # Full duplex: if the speaker and mic are the same speakerphone (hardware echo cancellation), keep
        # listening while speaking and stop talking the moment you start. On separate speakers the mic is muted
        # while speaking, because it would hear the assistant itself.
        bi = am.config.get("barge_in", "auto")
        if bi == "auto":
            din, dout = am.input_device(), am.output_device()
            self.barge_in = bool(din and dout and din.name == dout.name)
        else:
            self.barge_in = bool(bi)
        self.merge_s = float(am.config.get("merge_window_s", 1.0))
        self._held, self._timer = "", None
        self._gen = 0                    # response generation id: bumping it cancels the in-flight answer
        self._inflight = False
        self._last_verified = -1e9
        self.filler_delay = float(am.config.get("filler_delay_s", 1.4))
        self.active_until = (clock() + self.follow_window) if (self.continuous and am.config.get("start_active", True)) else 0.0
        self._resume_at = 0.0
        self.persona_key = getattr(responder.persona, "key", None)
        self.listener = Listener(am, stt, vad, self.handle, match, muted=self._muted,
                                 on_speech_start=self._speech_started,
                                 verify=verifier.verify if verifier else None,
                                 seg_kwargs={"end_silence_ms": int(am.config.get("end_silence_ms", 450)),
                                             "start_frames": int(am.config.get("start_frames", 2)),
                                             "max_utterance_s": float(am.config.get("max_utterance_s", 45))})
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
        # You started talking: drop whatever Vicktor was about to say or is saying (when he can hear you).
        speaking = self.speaker.is_speaking
        if (speaking and self.barge_in) or (self._inflight and not speaking):
            self.cancel_response()
            self.log("(interrupted)")

    def cancel_response(self) -> None:
        self._gen += 1
        self.speaker.stop()
        cancel = getattr(self.responder, "cancel", None)
        if cancel:
            cancel()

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
        if self.gated and h.speaker is None and h.speaker_status == "uncertain" and now - self._last_verified < 20:
            h.speaker = self.am.config.get("speaker_profile", "owner")   # mid-conversation, borderline score: still you
        if h.speaker:
            self._last_verified = now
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
        sw = SWITCH.match(re.sub(r"[^\w\s']", " ", command.lower()).strip())
        if sw:
            self._cancel_held()
            self.set_persona("doom" if "doom" in sw.group(1) else "vicktor")
            self.active_until = self.clock() + self.follow_window
            rest = re.sub(r"^(?:and|then|so|please|now)\s+", "", sw.group(2).strip())
            if not rest:                                     # smooth hand-over: greet in the new voice
                self._speak(self.responder.phrase("ready", "Ready."))
                return
            command = rest                                    # "switch to Doom and explain X" -> Doom answers X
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
        if QUIET_WORDS.search(command.lower()):                 # silent standby until you say a wake name
            self.speaker.stop()
            self.active_until = 0.0
            self.pending = None
            self.log("(standing by silently until called)")
            if self.audit:
                self.audit.write("quiet", speaker=h.speaker)
            return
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
        act = parse_action((self._held + " " + command).strip() if (self._held and not h.woke) else command) if self.automation else None
        if act is not None:
            self._cancel_held()
            if act.risk == CONFIRM:
                self.pending = (act, now + 15)
                self.active_until = now + 15
                self._speak(self.responder.phrase("confirm", "Shall I {what}?", what=act.describe))
                if self.audit:
                    self.audit.write("confirm_requested", kind=act.kind, params=act.params, speaker=h.speaker)
            else:
                self._run(act, h)
            return
        self._respond_or_hold(command, h)
        self.active_until = self.clock() + self.follow_window

    # -- long utterances: a pause in the middle of a thought should not trigger an answer ------------
    def _unfinished(self, text: str) -> bool:
        t = text.strip()
        if not t or re.search(r"[.?!]['\")]*$", t):
            return False
        return len(t.split()) >= 5 or bool(TRAILING.search(t.lower()))

    def _cancel_held(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._held = ""

    def _respond_or_hold(self, command: str, h) -> None:
        full = (self._held + " " + command).strip() if (self._held and not h.woke) else command
        self._cancel_held()
        # judge completeness from the *transcript as spoken* (Whisper adds . ? ! when a sentence is finished);
        # the wake-word matcher strips punctuation from `command`.
        local = getattr(self.responder, "local", None)
        if self.merge_s > 0 and self._unfinished(h.text) and not (local and local(full) is not None):
            self._held = full                                 # wait briefly: you may be mid-thought
            self._timer = threading.Timer(self.merge_s, self._flush_held)
            self._timer.daemon = True
            self._timer.start()
            return
        self._respond(full)

    def _flush_held(self) -> None:
        text, self._held, self._timer = self._held, "", None
        if text:
            self._respond(text)

    def _respond(self, command: str) -> None:
        """Answer without blocking the ears: sentences are spoken as they arrive, a short filler covers slow
        thinking, and a newer utterance (or you talking over it) cancels this answer."""
        self._gen += 1
        gen = self._gen
        quick = getattr(self.responder, "client", True) is None or (
            hasattr(self.responder, "local") and self.responder.local(command) is not None)
        if quick:                                              # instant local answer: no threads, no waiting
            answer = self.responder.reply(command)
            self.log(f"{self.persona_key or 'vicktor'}: {answer}")
            self._speak(answer)
            return
        stream = (self.responder.reply_stream(command) if hasattr(self.responder, "reply_stream")
                  else iter([self.responder.reply(command)]))
        q: "queue.Queue" = queue.Queue()
        END = object()
        self._inflight = True

        def pump() -> None:
            try:
                for sent in stream:
                    q.put(sent)
            except Exception as e:
                q.put(f"Something went wrong: {type(e).__name__}.")
            finally:
                q.put(END)

        threading.Thread(target=pump, daemon=True, name="reply").start()

        def sentences():
            first = True
            try:
                while True:
                    try:
                        item = q.get(timeout=self.filler_delay if first else 30)
                    except queue.Empty:
                        if first:                                   # thinking: say something short, keep waiting
                            first = False
                            yield self.responder.phrase("wait", "One moment.")
                            continue
                        return
                    first = False
                    if item is END or self._gen != gen:
                        return
                    self.log(f"{self.persona_key or 'vicktor'}: {item}")
                    yield item
            finally:
                if self._gen == gen:
                    self._inflight = False
                try:
                    stream.close()
                except Exception:
                    pass

        self.speaker.say_stream(sentences(), block=False)
        self._resume_at = self.clock() + 0.5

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
