"""Phase 3 orchestrator: listen -> wake word -> reply -> speak, with follow-ups and barge-in."""
from __future__ import annotations

import queue
import re
import subprocess

import numpy as np
import threading
import time
from typing import Callable

from backend.automation.intents import CONFIRM, NO, YES, parse as parse_action
from backend.security.injection_guard import HIGH as INJECTION_HIGH, scan as scan_injection
from .addressee import classify as classify_address
from backend.memory.store import redact
from backend.intelligence.conversation import ConversationState, ConversationStateMachine, SpeechPatternProcessor, speech_ready
from backend.intelligence.modes import MODES, Style, mode_prompt, parse_mode, parse_style, speech_rate
from backend.intelligence.mood import Mood, estimate
from .listener import Heard, Listener
from .noise_filter import RepeatGate, internally_repeated, is_hallucination

GREETING = re.compile(r"^\W*(hello|hallo|hi|hey|okay|ok)\b", re.I)
# A bare "stop" (not "stop the music", which is a media command): silences everything until you call again.
ACTION_NOTE = ("[You can operate the owner's Mac, but only through these fixed phrases: open <app>; close <app>; set the volume to <0-100>; "
               "volume up; volume down; mute; take a screenshot; search for <text>; open <folder> folder; find file <name>; open file <name>; "
               "create a folder called <name> on the desktop; take a note saying <text>; run the tests; git status; pause the music; next track; "
               "minimize the window; full screen; lock the screen; remember <text>; what do you remember about <topic>. If the owner's request is "
               "clearly one of these, even in different words or after a mishearing, reply with ONLY one line: ACTION: <that phrase> . "
               "Nothing else; the system announces the result. Otherwise answer normally and never claim you did something you did not.] ")
ACTION_LINE = re.compile(r"^ACTION:\s*(.+)$", re.I | re.S)
MEMORY_WRITES = {"remember", "note", "learn", "correct_memory"}
SAVE_WORDS = re.compile(r"\b(?:remember|save|note|write down|keep in mind|memori[sz]e|don'?t forget|learn)\b", re.I)
_WORDS_TO_N = {"one": 1, "1": 1, "a single": 1, "single": 1, "two": 2, "2": 2, "three": 3, "3": 3}


def sentence_cap(text: str) -> int:
    """'in one sentence', 'in two sentences', 'a single sentence' -> 1, 2, 1. Anything else: no cap (0)."""
    m = re.search(r"\b(?:in|within|using|with|just|only|as)?\s*(a single|single|one|1|two|2|three|3)\s+sentences?\b", text.lower())
    return _WORDS_TO_N.get(m.group(1), 0) if m else 0


def split_sentences(text: str) -> list:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _mostly_non_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 3 and sum(1 for c in letters if ord(c) > 0x024F) / len(letters) > 0.5
READ_ONLY = {"emergency_stop", "status", "lessons", "recall", "git_status", "find_file", "feedback"}
STRICT_STOP = re.compile(r"^(?:ok(?:ay)? |please |hey )*(stop|cancel|quiet|shut up|never ?mind|be quiet|enough|silence)"
                         r"(?: (?:it|that|talking|now|please|everything|responding|listening|speaking))*$")
STOP_WORDS = re.compile(r"^(stop|cancel|quiet|shut up|never ?mind|be quiet)\b")
_NAME = r"(doom|doctor doom|dr doom|vicktor|victor|viktor|vista|vickter|jarvis)"
SWITCH = re.compile(r"^(?:(?:please|let(?:'s| us|s)|can you|could you|i(?:'d| would) like to|i want to|i need to|now) )*"
                    r"(?:(?:switch|change|go|hand me over|hand over|swap) (?:me )?(?:over )?(?:back )?to|let me (?:talk|speak) (?:to|with)|"
                    r"i (?:need|want)|give me|let me have|bring me|"
                    r"(?:talk|speak) (?:to|with)|put on|bring (?:in|up)|get me|call(?: in)?|activate|open|launch|start|use|summon|wake) "
                    r"(?:the |up )?" + _NAME + r"(?: mode| voice| assistant)?\b\s*(.*)$")
TRAILING = re.compile(r"(\b(and|so|but|because|then|also|or|like|um|uh|well|plus|if|when|that|which|to|with|the|a|my|i|"
                      r"always|never|actually|maybe|about|for|of|is|are|can|will|would|should|could|not)\s*)$")
DETAIL = re.compile(r"\b(explain|in detail|detailed|step by step|steps|walk me through|list|write|draft|code|script|essay|compare|analy[sz]e|"
                    r"tell me about|teach|plan|roadmap|summari[sz]e|how (?:do|can|to|would)|why)\b")
DOOM_DEFAULT_CAP = 3                                    # sentences spoken for a plain question; detail requests are never cut
QUIET_WORDS = re.compile(r"(\bdon'?t (talk|speak|say anything|respond|answer)|\bdo not (talk|speak|respond|answer)|\bstay (quiet|silent)|"
                         r"\b(be|go) (quiet|silent)\b.*\buntil|\buntil i call|\bmute yourself|\bsilent mode)")
SLEEP_WORDS = re.compile(r"\b(that'?s all|goodbye|good bye|go to sleep)\b|^(?:please )?(?:go away|hide yourself|(?:close|quit|exit|dismiss) (?:the |this )?(?:bot|assistant|vicktor|doom))\W*$")


class Assistant:
    def __init__(self, am, stt, vad, speaker, responder, match: Callable,
                 clock: Callable[[], float] = time.monotonic, log: Callable = print,
                 verifier=None, automation=None, audit=None, bus=None, memory=None, metrics=None, usage=None, profile=None):
        self.profile, self._profile_note = profile, ""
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
        self.barge_confirm_s = float(am.config.get("barge_confirm_s", 0.3))
        self.repeats = RepeatGate(clock=clock)
        self._doubt = False
        self.conv_accept = float(am.config.get("conversation_accept_score", 0.25))   # while talking to him, scores this high are you
        self.unknown_below = float(am.config.get("speaker_uncertain_low", 0.30))   # the verifier's own 'clearly someone else' line
        self.quiet_floor = float(am.config.get("conversation_min_dbfs", -60.0))
        self._last_text, self._last_text_t = "", -1e9
        self.low_match = float(am.config.get("quiet_drop_below", 0.40))   # voice match under this AND doubtful words: do not answer aloud
        self._clarify_streak = 0                              # consecutive 'did you mean' questions; after two he stops asking
        self.unsure_below = float(am.config.get("unsure_below", 0.55))   # recogniser confidence under this -> ask, don't guess
        self.merge_s = float(am.config.get("merge_window_s", 1.0))
        self._held, self._timer = "", None
        self._gen = 0                    # response generation id: bumping it cancels the in-flight answer
        self._inflight = False
        self._last_verified = -1e9
        self.filler_delay = float(am.config.get("filler_delay_s", 1.4))
        # Strict activation: silent until you say "Hello Vicktor" / "Hello Doom"; "stop" silences everything again.
        self.strict = bool(am.config.get("strict_activation", True))
        start_active = am.config.get("start_active", not self.strict)
        self.active_until = (clock() + self.follow_window) if (self.continuous and start_active and not self.strict) else 0.0
        self._resume_at = 0.0
        self.persona_key = getattr(responder.persona, "key", None)
        self.listener = Listener(am, stt, vad, self.handle, match, muted=self._muted,
                                 on_speech_start=self._speech_started,
                                 verify=verifier.verify if verifier else None,
                                 on_level=self._level,
                                 seg_kwargs={"end_silence_ms": int(am.config.get("end_silence_ms", 450)),
                                             "start_frames": int(am.config.get("start_frames", 2)),
                                             "max_utterance_s": float(am.config.get("max_utterance_s", 45))})
        self.listener.on_utterance = self._utterance
        self.gated = verifier is not None
        if hasattr(speaker, "on_speaking"):
            speaker.on_speaking = self._speaking_changed
        self.automation, self.audit, self.bus = automation, audit, bus
        self.mic_muted = False
        self.memory, self.metrics, self.usage = memory, metrics, usage
        self.privacy_fn = None                                      # set by the launcher: what leaves this Mac, for the dashboard
        self.notify_fn = self._desktop_notify                       # replaceable in tests
        self._unspoken_buf, self._unspoken_timer, self._unspoken_lock = [], None, threading.Lock()
        self._last_audio_note = {}
        am.event_cb = self._audio_event
        if hasattr(speaker, "on_unspoken"):
            speaker.on_unspoken = self._unspoken
        self.mode, self.style, self.mood = MODES["normal"], Style(), Mood()
        # human conversation behaviour: speech patterns, topics, interruptions, an event-driven state machine
        self.patterns = SpeechPatternProcessor()
        self.conv = ConversationState(clock)
        self.conv.env = lambda: {"microphone": getattr(am.input_device(), "name", None), "speaker": getattr(am.output_device(), "name", None)}
        self.sm = ConversationStateMachine(clock, on_change=lambda s, why: self._conv_emit())
        self.incomplete_wait_s = float(am.config.get("incomplete_wait_s", 2.5))   # a clearly unfinished sentence: wait this long for the rest
        self._last_go_on, self._barge_t0 = -1e9, None
        self._base = {"rms": 0.06, "wps": 2.6, "pitch_cv": 0.18}      # your own usual loudness / pace / pitch movement (learned)
        self._t_req = None
        if hasattr(responder, "context_fn"):
            responder.context_fn = self._context
        if hasattr(responder, "on_brain"):
            responder.on_brain = self._brain_status
        if hasattr(responder, "on_backup"):
            responder.on_backup = self._backup_status
        self._brain_ok = True
        self.pending = None            # (Action, expires_at) awaiting a spoken yes/no
        self._levels, self._warned, self._heard_n, self._unsure_n = [], {}, 0, 0
        self.confirm_min = float(am.config.get("confirm_min_score", 0.55))   # a yes to a risky action needs a stronger voice match than chat does
        self._refused: set = set()     # protected-app refusals already given this session
        self._last_denied = -1e9
        if automation is not None and getattr(automation, "on_stop", None) is None:
            automation.on_stop = self.emergency_stop
        if automation is not None and getattr(automation, "notify", None) is None:
            automation.notify = self._notify

    # -- UI bridge ------------------------------------------------------------------------------------
    def _emit(self, type: str, **data) -> None:
        if self.bus is not None:
            self.bus.emit(type, **data)

    def _utterance(self, info: dict) -> None:
        """Every utterance the microphone produced, with what the recogniser made of it: the live accuracy diagnostics."""
        if self.metrics is not None and info.get("outcome") == "heard" and info.get("latency_s") is not None:
            self.metrics.record("stt", float(info.get("stt_seconds", 0.0)))
        self._emit("utterance", value={k: v for k, v in info.items() if k != "text"} | {"text": redact(info.get("text", ""))})
        self._watch_speech_health(info)

    def _watch_speech_health(self, info: dict) -> None:
        """Two gentle warnings from real numbers: your voice keeps arriving too quiet, and too many lines come out unsure."""
        now = self.clock()
        db = (info.get("audio") or {}).get("rms_dbfs")
        if db is not None and info.get("outcome") in ("heard", "ignored", "rejected"):
            self._levels.append(float(db))
            self._levels = self._levels[-8:]
            if len(self._levels) >= 8 and sorted(self._levels)[4] < -45 and now - self._warned.get("quiet", -1e9) > 300:
                self._warned["quiet"] = now
                self._emit("note", text="Your voice keeps arriving quietly (median under -45 dBFS). Move closer to the mic or raise its input level.", level="warn")
        if info.get("outcome") == "heard":
            self._heard_n += 1
            self._unsure_n += 1 if info.get("quality") == "low" else 0
            if self._heard_n >= 10 and self._unsure_n / self._heard_n > 0.20 and now - self._warned.get("unsure", -1e9) > 600:
                self._warned["unsure"] = now
                self._emit("note", text=f"{round(100 * self._unsure_n / self._heard_n)}% of what I heard this session was unsure ({self._unsure_n} of {self._heard_n}). "
                                        "Check the room noise and the mic distance.", level="warn")

    @staticmethod
    def unsure_reason(h: Heard) -> str:
        """Why a line was marked unsure, in words you can act on."""
        why = []
        if getattr(h, "models_agree", None) is False:
            why.append("the two recognisers disagreed")
        db = (getattr(h, "audio", None) or {}).get("rms_dbfs")
        if db is not None and db < -42:
            why.append(f"it was quiet ({db} dBFS)")
        for r in getattr(h, "reasons", ()) or ():
            why.append(str(r))
        if not why:
            why.append(f"low recogniser confidence ({round(getattr(h, 'stt_conf', 0.0), 2)})")
        return "; ".join(why)

    def _heard(self, h: Heard, accepted: bool, reason: str = "") -> None:
        self._emit("heard", text=redact(h.text), woke=h.woke, speaker=h.speaker, score=h.speaker_score, status=h.speaker_status,
                   accepted=accepted, reason=reason, typed=h.typed, persona=h.persona, utt=h.utt_id, quality=h.quality)

    def _state(self, value: str) -> None:
        self._emit("state", value=value)

    def _level(self, rms: float) -> None:
        if self.bus is not None and not self.mic_muted:
            self.bus.emit("level", v=min(1.0, rms * 12))

    def _speaking_changed(self, speaking: bool) -> None:
        self.sm.go("SPEAKING" if speaking else ("LISTENING" if self.active_until > self.clock() else "IDLE"), "speaker")
        if speaking:
            if self._t_req is not None and self.metrics is not None:
                t0, lat = self._t_req
                self.metrics.record("first_audio", lat + (self.clock() - t0))      # end of your speech -> first audible sound
                self._emit("metrics", value=self.metrics.summary())
            self._t_req = None
            self._state("speaking")
        else:
            self._state("thinking" if self._inflight else ("listening" if self.active_until > self.clock() else "standby"))

    def ui_set_persona(self, key: str) -> None:
        self.set_persona(key)
        self._speak(self.responder.phrase("ready", "Ready."))

    def ui_stop(self) -> None:
        self.cancel_response()
        self.emergency_stop()
        if self.automation is not None and getattr(self.automation, "agent", None) is not None:
            self.automation.agent.cancel()
        self._state("standby")

    def ui_set_barge_in(self, on: bool) -> None:
        """Talk-over: True = you can interrupt a reply by speaking. (With a separate speaker its own voice can echo into the mic.)"""
        self.barge_in = bool(on)
        if self.bus is not None:
            cur = dict(self.bus.state.get("devices") or {})
            cur["duplex"] = self.barge_in
            self._emit("devices", value=cur)

    def ui_mute(self, muted: bool) -> None:
        self.mic_muted = bool(muted)
        self._emit("muted", value=self.mic_muted)
        if muted:
            self.listener.seg.reset()
        self._state("muted" if muted else ("listening" if self.active_until > self.clock() else "standby"))

    def ui_confirm(self, ok: bool) -> None:
        if self.pending is None:
            return
        self.handle(self._synthetic("yes" if ok else "no"))

    def ui_text(self, text: str) -> None:
        """A command typed in the UI: same path as speech, treated as coming from you."""
        if self.active_until <= self.clock():
            self.active_until = self.clock() + self.follow_window      # typing a command is a deliberate call
        m = self.match(text)
        h = self._synthetic(text)
        if m:
            h.woke, h.command, h.score = True, m[0], m[1]
            h.persona = m[2] if len(m) > 2 else None
        self.handle(h)

    def _synthetic(self, text: str) -> Heard:
        return Heard(text, False, "", 0.0, 0.0, 0.0, self.am.config.get("speaker_profile", "owner"), 1.0, "verified", typed=True)

    # Don't hear ourselves: mute while speaking (unless barge-in is on) plus a short tail.
    def _muted(self) -> bool:
        if self.mic_muted:
            return True
        if self.speaker.is_speaking:
            self._resume_at = self.clock() + 0.5
            return not self.barge_in
        return self.clock() < self._resume_at

    def _owner_speaking(self) -> bool:
        """True unless the voice check says the person talking over him is somebody else (or the TV)."""
        verify = getattr(self.listener, "verify", None)
        buf = getattr(getattr(self.listener, "seg", None), "buf", None)
        if verify is None or not buf:
            return True                                      # no voice gate: any speech may interrupt, as before
        try:
            audio = np.concatenate(list(buf))
            if len(audio) < 1.0 * 16000:
                return False                                 # too short to verify: keep talking, the full utterance decides
            return verify(audio).status in ("verified", "uncertain")
        except Exception:
            return False

    def _speech_started(self) -> None:
        if hasattr(self.listener, "min_dbfs"):                      # hear quieter speech while you are talking to him
            self.listener.min_dbfs = self.quiet_floor if self.clock() < self.active_until else -52.0
        # You started talking: drop whatever Vicktor was about to say or is saying (when he can hear you).
        # While he is only *thinking* (nothing audible yet), noise must never kill the pending answer: a TV or a
        # passer-by used to cancel it silently. A new command from you replaces it through the generation counter.
        speaking = self.speaker.is_speaking
        if not speaking:
            self.sm.go("SPEECH_IN_PROGRESS", "you started talking")
        if not (speaking and self.barge_in):
            return
        self._barge_t0 = self._barge_t0 or self.clock()
        if self.barge_confirm_s > 0:
            # his own voice leaking into the mic must not cut him off: wait until you are *still* talking
            gated = getattr(self.listener, "verify", None) is not None
            threading.Timer(max(self.barge_confirm_s, 1.1) if gated else self.barge_confirm_s, self._confirm_barge_in).start()
            return
        self._interrupt()

    def _confirm_barge_in(self) -> None:
        if self.listener.seg.active and self.speaker.is_speaking and self._owner_speaking():
            self._interrupt()

    def _interrupt(self) -> None:
        cut = self.conv.reply_interrupted()                    # remember where he was, so "where exactly?" means what he just said
        t_stop = self.clock()
        self.cancel_response()
        if self.metrics is not None:
            self.metrics.record("stop_call", self.clock() - t_stop)                          # how long stopping the audio itself took
            if self._barge_t0 is not None:
                self.metrics.record("barge_in", self.clock() - self._barge_t0)               # you started talking -> his audio stopped
        self._barge_t0 = None
        self.sm.interrupt()
        self._state("listening")
        if cut:
            self._emit("note", text="Interrupted: the rest of that reply was dropped.", level="info")
        self.log("(interrupted)")

    def cancel_response(self) -> None:
        self._gen += 1
        self._inflight = False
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
        self._emit("persona", value=key)

    def idle_for(self) -> float:
        """Seconds since the room last made a sound the assistant heard."""
        return self.clock() - getattr(self, "_last_heard_t", -1e9)

    def handle(self, h: Heard) -> None:
        self._last_heard_t = self.clock()                      # anything heard, wanted or not: background work waits until it is quiet
        now = self.clock()
        in_conversation = now < self.active_until
        owner_like = bool(h.speaker) or h.speaker_status in ("verified", "uncertain", "too_short") or \
            (h.speaker_status == "unknown" and self.conv_accept <= h.speaker_score < self.unknown_below)
        weak_stock = is_hallucination(h.text) and h.speaker_status != "verified" and h.speaker_score < self.confirm_min   # "Thank you." that did not pass the voice check is a phantom
        if (not h.typed and not h.woke and not (in_conversation and owner_like and not weak_stock)       # mid-conversation, your words are never "junk"
                and not STRICT_STOP.match(re.sub(r"[^\w\s']", " ", h.text.lower()).strip())
                and (is_hallucination(h.text) or internally_repeated(h.text) or self.repeats.repeated(h.text))):
            return                                   # made-up phrase, a loop, or a TV repeating itself: not speech to us
        if (not h.typed and h.woke and classify_address(h.text) == "MENTION"
                and not STRICT_STOP.match(re.sub(r"[^\w\s']", " ", h.text.lower()).strip())):
            self.log(f"(talking about me, not to me) {redact(h.text)!r}")            # "Vicktor is helping me with my project" is not a call
            self._heard(h, False, "mention")
            return
        norm = re.sub(r"[^\w\s']", " ", (h.command if h.woke else h.text).lower()).strip()
        norm = re.sub(r"\s+", " ", norm)
        full_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", h.text.lower())).strip()
        if (not h.typed and h.woke and full_norm and full_norm == self._last_text and now - self._last_text_t < 1.5
                and not STRICT_STOP.match(full_norm)):
            return                                   # the very same call twice within 1.5 s: one utterance seen twice
        stop_now = bool(STRICT_STOP.match(norm))
        activating = False
        if in_conversation:
            command = h.command if h.woke else h.text
        elif self.strict:
            if h.woke and (GREETING.match(h.text) or owner_like or h.speaker_status == "unchecked"):
                activating, command = True, h.command           # "Hello Vicktor", or simply his name in your voice, calls him
            else:
                self.log(f"heard (ignored, standing by): {redact(h.text)!r}")
                self._heard(h, False, "standby")
                return
        elif h.woke:
            command = h.command
        else:
            self.log(f"heard (ignored): {redact(h.text)!r}")
            self._heard(h, False, "standby")
            return
        if self.gated and h.speaker is None and (in_conversation or activating) and owner_like:
            h.speaker = self.am.config.get("speaker_profile", "owner")   # you are talking to him: a borderline score is still you
        if self.gated and h.speaker is None and h.speaker_status == "uncertain" and (activating or now - self._last_verified < 20):
            h.speaker = self.am.config.get("speaker_profile", "owner")   # mid-conversation, borderline score: still you
        if h.speaker:
            self._last_verified = now
        if self.gated and h.speaker is None:
            # Unknown / uncertain voice: ignore, except the harmless 'stop' (also for clips too short to verify).
            if not (stop_now and h.speaker_status in ("too_short", "uncertain")):
                self.log(f"voice not recognised ({h.speaker_status}, score {h.speaker_score}); ignoring: {redact(h.text)!r}")
                self._heard(h, False, {"too_short": "short", "uncertain": "unclear"}.get(h.speaker_status, "voice"))
                if self.audit:
                    self.audit.write("denied", status=h.speaker_status, score=h.speaker_score, heard=redact(h.text))
                if h.woke and h.speaker_status == "unknown" and not self.strict and now - self._last_denied > 30:
                    self._last_denied = now
                    self._speak(self.responder.phrase("denied", "I don't recognise that voice."))
                return
        if h.woke:
            self._last_text, self._last_text_t = full_norm, now      # an accepted call: an identical one a moment later is the same audio
        doubtful = (getattr(h, "quality", "ok") == "low" or getattr(h, "stt_conf", 1.0) < self.unsure_below)
        if (not h.typed and not h.woke and not activating and not stop_now and self.gated and h.speaker_score < self.low_match and doubtful
                and now >= getattr(self, "_call_grace_until", 0.0)):
            # a borderline voice match AND words the recogniser was unsure of: most likely TV or someone else. Say nothing aloud;
            # show it quietly. (A clear line, or any line that matches your voice, is still answered.)
            self.log(f"(didn't catch that: voice match {h.speaker_score}, unsure words) {redact(h.text)!r}")
            self._heard(h, False, "unclear")
            self._emit("note", text="Didn't catch that (weak voice match and unsure words), so I stayed quiet.", level="info")
            return
        if not h.typed and self.gated and h.speaker_score < self.confirm_min:
            level, names = scan_injection(h.text)
            if level == INJECTION_HIGH:                     # "ignore all previous instructions" from a voice that is not clearly yours
                self.log(f"(blocked: prompt-injection phrasing from a weakly matched voice: {', '.join(names)})")
                if self.audit:
                    self.audit.write("injection_blocked", patterns=names, score=h.speaker_score)
                self._heard(h, False, "injection")
                self._emit("note", text="Ignored a line that looked like an instruction aimed at the AI, from a voice that isn't clearly yours.", level="warn")
                return
        if doubtful and not h.typed:
            self._emit("note", text=f"Not sure what I heard: {self.unsure_reason(h)}.", level="info")
        self._heard(h, True)
        if h.woke and h.persona and h.persona != self.persona_key:
            self.set_persona(h.persona)          # "Doom, ..." / "Vicktor, ..." picks the voice
        sw = SWITCH.match(re.sub(r"[^\w\s']", " ", command.lower()).strip()) or (
            SWITCH.match(re.sub(r"[^\w\s']", " ", h.text.lower()).strip()) if h.woke else None)
        if sw:
            self._cancel_held()
            self.set_persona("doom" if "doom" in sw.group(1) else "vicktor")
            self.active_until = self.clock() + self.follow_window
            rest = re.sub(r"^(?:and|then|so|please|now)\s+", "", sw.group(2).strip())
            if re.fullmatch(r"(?:please|now|for (?:this|me|that)|again|instead|then|okay|ok|thanks?)", rest):
                rest = ""                                     # filler after the name is not a question
            if not rest:                                     # smooth hand-over: greet in the new voice
                self._speak(self.responder.phrase("ready", "Ready."))
                return
            command = rest                                    # "switch to Doom and explain X" -> Doom answers X
        if h.woke and SLEEP_WORDS.search(h.text.lower()) and not SLEEP_WORDS.search(command.lower()):
            self.active_until = 0.0                               # "close Vicktor": the name is stripped from the command, so check the whole line
            self._speak(self.responder.phrase("sleep", "Okay. Say Vicktor when you need me."))
            return
        if _mostly_non_latin(command):
            self._speak("I can only understand English right now. Other languages, Kannada included, are not set up yet.")
            return
        cl = self.patterns.process(command)                       # fillers, stutters, "no wait, ...", false starts, unfinished sentences
        if command.strip() and not cl.text.strip() and not (activating or cl.topic_change):
            if in_conversation:
                self.active_until = self.clock() + self.follow_window         # only "um..." / "hmm": keep listening, say nothing
            return
        command = cl.text
        if not stop_now:
            self.conv.user_turn(cl)
            self.sm.go("INTENT_RESOLUTION", cl.kind)
        self._last_h = h
        self._t_req = (self.clock(), 0.0 if h.typed else float(h.latency_after_speech)) if command.strip() else None
        if self.metrics is not None and not h.typed:
            self.metrics.record("stt", float(h.stt_seconds))
        if command.strip():
            self._update_mood(command, h)
        self.log(f"you ({h.speaker or 'unverified'}): {redact(command) or '(wake word only)'}")
        if h.woke and not command.strip():
            self._call_grace_until = now + self.CALL_GRACE_S         # "Hello Doom," ... pause ... "what time is it?" is one request
        if self.pending and now < self.pending[1]:
            act, expires = self.pending
            said = command.strip().lower()
            if YES.match(said) and not h.typed and self.gated and h.speaker_score < self.confirm_min:
                # a "yes" that only weakly matches your voice must not run a risky action; ask again, keep the question open
                self.log(f"(confirmation refused: voice match {h.speaker_score} below {self.confirm_min}) {act.kind}")
                if self.audit:
                    self.audit.write("confirm_rejected", kind=act.kind, score=h.speaker_score, speaker=h.speaker)
                self._emit("note", text=f"Rejected: weak voice match ({h.speaker_score}) for '{act.describe}'.", level="warn")
                self._speak("I didn't recognise your voice well enough for that. Please say yes again.")
                self.active_until = now + 15
                return
            self.pending = None
            self._emit("pending", value=None)
            if YES.match(said):
                if self.audit:
                    self.audit.write("confirm_accepted", kind=act.kind, score=h.speaker_score, speaker=h.speaker)
                self._run(act, h)
                return
            if NO.match(said):
                self._speak(self.responder.phrase("cancelled", "Cancelled."))
                if self.audit:
                    self.audit.write("cancelled", kind=act.kind, speaker=h.speaker)
                return
            if command.strip() and not stop_now:                # a different request: the open question is dropped, and he says so
                self._emit("note", text=f"Dropped the pending question: {act.describe}.", level="info")
                self._speak(f"Okay, I won't {act.describe}.")
        self.pending = None
        if stop_now:                                            # "stop": cut off everything, say nothing, wait to be called
            self.go_silent()
            if self.audit:
                self.audit.write("stop", speaker=h.speaker)
            return
        if activating:                                           # woken by "Hello Vicktor/Doom"
            threading.Thread(target=getattr(self.responder, "warm", lambda: None), daemon=True).start()   # have Claude ready
            self.active_until = self.clock() + self.follow_window
            self._state("listening")
            if not command.strip():
                self._speak(self.responder.phrase("ready", "Ready."))
                return
        if cl.hold:                                              # "wait" / "hold on": go quiet and listen, no reply
            self.speaker.stop()
            self.cancel_response()
            self.active_until = self.clock() + max(self.follow_window, 120.0)
            self.sm.go("WAITING_FOR_USER", "hold")
            self._state("listening")
            return
        if (cl.topic_change and not command.strip() and self.profile is not None
                and re.search(r"\b(?:forget|delete|erase|remove) (?:that|what i (?:just )?(?:said|told you))\W*$", h.text.lower())):
            gone = self.profile.forget_last()                    # "forget that" right after it learned or used a fact means that fact
            if gone is not None:
                self._speak(f"Forgotten: your {gone['slot']} was {gone['value']}." + (" Your earlier answer is current again." if gone.get("supersedes") else ""))
                if self.audit is not None:
                    self.audit.write("profile", change="forgotten", slot=gone["slot"], source="owner")
                self._emit("memory", value={"count": self.memory.count() if self.memory is not None else 0})
                self.active_until = self.clock() + self.follow_window
                return
        if cl.topic_change and not command.strip():              # "forget that for now" with nothing after it
            self._speak(self.responder.phrase("ack", "Done.").rstrip(".") + ". Setting that aside." if False else "Setting that aside.")
            self.active_until = self.clock() + self.follow_window
            return
        if cl.resume and len(command.split()) <= 4 and not self.conv.interrupted and not self.conv.summary()["suspended"] and not self._held:
            self._speak("Go on, I'm listening.")                 # nothing to resume
            self.active_until = self.clock() + self.follow_window
            return
        if cl.incomplete and not h.typed and command.strip() and not stop_now:     # an unfinished sentence is never acted on
            self._hold_fragment((self._held + " " + command).strip() if (self._held and not h.woke) else command)
            self.active_until = self.clock() + self.follow_window
            return
        if QUIET_WORDS.search(command.lower()):                 # silent standby until you say a wake name
            self.speaker.stop()
            self.active_until = 0.0
            self.pending = None
            self.log("(standing by silently until called)")
            if self.audit:
                self.audit.write("quiet", speaker=h.speaker)
            return
        if SLEEP_WORDS.search(command.lower()) or (h.woke and SLEEP_WORDS.search(h.text.lower())):
            self.active_until = 0.0
            self._speak(self.responder.phrase("sleep", "Okay. Say Vicktor when you need me."))
            return
        if self._voice_commands(command):
            self._cancel_held()
            return
        if self.mode.listen_only:                               # Listening mode: transcribe only, never answer or act
            self.log(f"(listening mode) {command}")
            self.active_until = self.clock() + self.follow_window
            return
        text_for_action = (self._held + " " + command).strip() if (self._held and not h.woke) else command
        act = parse_action(text_for_action) if self.automation else None
        if act is None and self.automation and self._aliases() is not None:
            learned = self._aliases().alias(text_for_action)            # a shortcut Claude worked out for you earlier
            act = parse_action(learned) if learned else None
        if act is not None:
            self._cancel_held()
            self._dispatch(act, h, now)
            return
        self._respond_or_hold(command, h)
        self.active_until = self.clock() + self.follow_window

    def _dispatch(self, act, h, now: float) -> None:
        """Run an allowlisted action, or ask for a spoken yes first when it is risky (or in secure mode)."""
        refuse = getattr(self.automation, "protected_reason", lambda a: None)(act)
        if refuse:                                              # protected: say so now, never ask a yes/no we would then refuse
            self._refused.add(act.kind + str(act.params))
            self._speak(refuse)
            if self.audit:
                self.audit.write("protected_refused", kind=act.kind, params=act.params, speaker=h.speaker)
            return
        if act.risk == CONFIRM or (self.mode.confirm_actions and act.kind not in READ_ONLY):
            self.pending = (act, now + 15)
            self._emit("pending", value={"kind": act.kind, "describe": act.describe, "expires": 15})
            threading.Timer(15.5, lambda a=act: self._expire_pending(a)).start()
            self.active_until = now + 15
            self._speak(self.responder.phrase("confirm", "Shall I {what}?", what=act.describe))
            if self.audit:
                self.audit.write("confirm_requested", kind=act.kind, params=act.params, speaker=h.speaker)
        else:
            self._run(act, h)

    def _aliases(self):
        return getattr(self.responder, "training", None)

    def _claude_routed(self, phrase: str) -> None:
        """Claude understood a request the local rules did not and named an allowlisted action for it. The phrase goes through
        the very same parser, risk rules and confirmations as a spoken command: Claude can only pick, never invent, actions."""
        act = parse_action(phrase) if self.automation else None
        h = getattr(self, "_last_h", None)
        if act is None or h is None:
            self._speak("I understood that, but I can't do it yet.")
            return
        if act.kind in MEMORY_WRITES and not SAVE_WORDS.search(self._routed_from or ""):
            self.log(f"(refused: Claude asked to save something you did not ask to save) {phrase!r}")
            if self.audit:
                self.audit.write("routed_refused", phrase=phrase, why="no explicit save request", speaker=h.speaker)
            return                                                      # a "yes" or a remark is never a request to write memory
        if (act.kind not in READ_ONLY and not getattr(h, "typed", False) and self.gated
                and getattr(h, "speaker_score", 1.0) < self.confirm_min):
            self.log(f"(refused: voice match {h.speaker_score} below {self.confirm_min} for a model-chosen action) {phrase!r}")
            if self.audit:
                self.audit.write("routed_refused", phrase=phrase, why="weak voice", score=h.speaker_score, speaker=h.speaker)
            self._speak("I didn't recognise your voice well enough to do that. Say it again, or type it.")
            return
        self.log(f"claude routed -> {phrase!r}")
        if self.audit:
            self.audit.write("routed", phrase=phrase, speaker=h.speaker)
        tr = self._aliases()
        try:
            if tr is not None and hasattr(tr, "add_alias") and h.text:
                tr.add_alias(self._routed_from, phrase)                  # next time this wording works instantly, without Claude
        except OSError:
            pass                                                         # never let bookkeeping stop the action itself
        self._dispatch(act, h, self.clock())

    # -- audio devices: changes, fallbacks, and never leaving you without an answer -----------------------------
    _AUDIO_ERRORS = {"error", "output_failed", "input_unavailable", "output_unavailable", "text_fallback"}
    _AUDIO_RECOVERIES = {"fallback", "device_connected", "input_active", "output_active"}

    def _audio_event(self, ev: dict) -> None:
        kind = ev.get("kind", "")
        if self.metrics is not None:
            what = f"{kind}: " + ", ".join(f"{k}={v}" for k, v in ev.items() if k not in ("t", "kind") and v)
            if kind in self._AUDIO_ERRORS:
                self.metrics.event("error", what)
            elif kind in self._AUDIO_RECOVERIES and (kind in ("fallback", "device_connected") or ev.get("was")):
                self.metrics.event("recovery", what)
        if kind in ("fallback", "device_connected", "device_disconnected", "selection", "output_failed", "input_unavailable"):
            self.conv.device_changed()                              # the conversation carries on; Claude is told the change is temporary
        if kind in ("input_unavailable", "output_failed"):
            self.sm.go("AUDIO_RECOVERY", kind)
        elif kind in ("fallback", "device_connected", "input_active", "output_active"):
            self.sm.audio_restored()
        self.log(f"[audio] {kind} {ev.get('name') or ev.get('failed') or ''} {('-> ' + ev['to']) if ev.get('to') else ''}".strip())
        if kind == "input_unavailable":
            self._desktop_notify_once("mic", "Vicktor can't hear you", "No microphone is available, so I'm not listening. Connect one or pick another input.")
        threading.Thread(target=self._emit_audio_status, daemon=True, name="audio-status").start()

    def _conv_emit(self) -> None:
        self._emit("conv", value={**self.sm.snapshot(), **self.conv.summary()})

    def _emit_audio_status(self) -> None:
        try:
            self._emit("audio", value=self.am.status())
        except Exception:
            pass

    def _unspoken(self, text: str) -> None:
        """No speaker could play this sentence. It is already on the dashboard; collect the sentences of this answer and raise one
        macOS notification with all of it (rate-limited)."""
        self.am.emit("text_fallback", text=text[:60])
        with self._unspoken_lock:
            self._unspoken_buf.append(text)
            if self._unspoken_timer is None:
                self._unspoken_timer = threading.Timer(0.8, self._flush_unspoken)
                self._unspoken_timer.daemon = True
                self._unspoken_timer.start()

    def _flush_unspoken(self) -> None:
        with self._unspoken_lock:
            text, self._unspoken_buf, self._unspoken_timer = " ".join(self._unspoken_buf), [], None
        self._desktop_notify_once("spk", f"{(self.persona_key or 'vicktor').title()} (no speaker available)", text)

    def _desktop_notify_once(self, key: str, title: str, text: str, every: float = 20.0) -> None:
        now = self.clock()
        if now - self._last_audio_note.get(key, -1e9) >= every:
            self._last_audio_note[key] = now
            self.notify_fn(title, text)

    @staticmethod
    def _desktop_notify(title: str, text: str) -> None:
        clean = lambda x, n: re.sub(r'[\\"\x00-\x1f]', " ", x)[:n]            # fixed template, quotes and control characters removed
        try:
            subprocess.run(["osascript", "-e", f'display notification "{clean(text, 180)}" with title "{clean(title, 60)}"'],
                           capture_output=True, timeout=5)
        except Exception:
            pass

    # -- voice modes, speaking style, mood hint, shared-memory context --------------------------------------
    def set_mode(self, key: str) -> None:
        self.mode = MODES[key]
        self._apply_mode()
        self._emit("mode", value={"key": key, "label": self.mode.label})
        if self.audit:
            self.audit.write("mode", mode=key)

    def _apply_mode(self) -> None:
        if hasattr(self.speaker, "rate_scale"):
            self.speaker.rate_scale = speech_rate(1.0, self.mode, self.style)
        kn = self.mode.language == "kn"
        stt = getattr(self.listener, "stt", None)
        if hasattr(stt, "set_multilingual"):
            # default: the fast English model writes Kannada phonetically in English letters and Claude reads that.
            # opt in to a multilingual Whisper (slower, needs a download) with kannada_multilingual_stt: true
            stt.set_multilingual(kn and bool(self.am.config.get("kannada_multilingual_stt", False)))
        if hasattr(self.speaker, "lang_voice"):
            voice = None
            if kn:
                from .text_to_speech import installed_voices
                voice = ("Soumya", 165) if "Soumya" in installed_voices() else None
            self.speaker.lang_voice = voice

    def _voice_commands(self, command: str) -> bool:
        """'switch to developer mode', 'be more concise', 'speak slowly', 'stop analysing my mood' ... -> handled here."""
        mk = parse_mode(command)
        if mk:
            self.set_mode(mk)
            kn = MODES[mk].language == "kn"
            self._speak(("ಕನ್ನಡ ಮೋಡ್ ಸಕ್ರಿಯವಾಗಿದೆ." if kn else f"{MODES[mk].label} mode.") if mk != "listening" else "Listening mode. I'll only transcribe until you switch back.")
            return True
        st = parse_style(command)
        if st:
            what, val = st
            if what == "reset":
                self.style = Style(mood_aware=self.style.mood_aware)
                msg = "Back to my normal style."
            elif what == "mood":
                self.style.mood_aware = val == "on"
                msg = "Okay, I'll stop reading your mood." if val == "off" else "Okay, I'll pay attention to how you sound again."
            else:
                setattr(self.style, what, val)
                msg = {"concise": "Shorter answers from now on.", "detailed": "I'll explain in detail.",
                       "slow": "Speaking more slowly.", "fast": "Speaking faster."}[val]
            self._apply_mode()
            self._emit("style", value={"length": self.style.length, "pace": self.style.pace, "mood_aware": self.style.mood_aware})
            if what == "length" and self.profile is not None and re.match(r"^i\s+(?:prefer|like|want|need)\b", command.lower()):
                if self._learn_profile(command):               # "I prefer short answers" is a lasting preference, not only for this session
                    msg += " I'll remember that."
            self._speak(msg)
            return True
        return False

    def _update_mood(self, command: str, h: Heard) -> None:
        if not self.style.mood_aware:
            self.mood = Mood()
        else:
            self.mood = estimate(command, feats=h.feats, baseline=self._base)
        f = h.feats
        if f and h.speaker and f.get("secs", 0) > 1.2:               # learn what is normal for *you*, slowly
            for k in self._base:
                if f.get(k):
                    self._base[k] = 0.9 * self._base[k] + 0.1 * f[k]
        self._emit("mood", value={"label": self.mood.label, "confidence": self.mood.confidence, "stated": self.mood.stated})

    def _learn_profile(self, command: str) -> str:
        """Explicit statements by the verified owner (or typed in the console) become facts. Returns a one-line spoken confirmation, or ''.
        Nothing from anyone else, and nothing from a doubtful transcript."""
        h = getattr(self, "_last_h", None)
        src = ("typed" if getattr(h, "typed", False) else
               "owner-voice" if (h is not None and getattr(h, "speaker", None) and getattr(h, "speaker_status", "") == "verified") else "")   # a borderline or unchecked voice teaches it nothing
        if not src:
            return ""
        try:
            from backend.automation.intents import _with_case
            changes = self.profile.learn(_with_case(h.text, command) if getattr(h, "text", "") else command, src)      # keep 'VS Code' as you said it
        except Exception as e:                                         # noqa: BLE001  (learning must never break a conversation)
            self.log(f"(profile learning failed: {type(e).__name__}: {e})")
            return ""
        from backend.memory.profile import acknowledgement
        for c in changes:
            if c.get("ok") and c.get("change") in ("new", "revised"):
                self._emit("note", text=f"Learned: your {c['slot']} is {c['value']}" + (f" (was {c['old']})" if c.get("old") else ""), level="info")
                if self.audit is not None:
                    self.audit.write("profile", change=c["change"], slot=c["slot"], source=src)
        return acknowledgement(changes)

    def _context(self, text: str) -> str:
        """Per-turn extras for Claude: shared memory, a tentative mood hint, the voice mode. Both assistants see the same."""
        out = self.conv.note(text)
        if self.memory is not None:
            out += self.memory.context_block(text)
        if self.profile is not None:
            out += self.profile.context_block(text)
        if self.style.mood_aware:
            out += self.mood.hint()
        out += (mode_prompt(self.mode, self.style) + " ").lstrip() if (self.mode.prompt or self.style.length) else ""
        if self.automation is not None and not self.mode.listen_only:
            out += ACTION_NOTE
        return out

    def _backup_status(self, active: bool, detail: str) -> None:
        """Claude's allowance ran out (or came back): say so on screen, in the history panel and in the brain badge."""
        text = (f"Claude is limited right now: answering with {detail or 'a backup'} (not Claude) until it renews." if active
                else "Claude is available again.")
        self.log(text)
        self._emit("note", text=text, level="warn" if active else "info")
        self._emit("brain", value={"ok": not active or detail == "lighter Claude model", "detail": f"backup: {detail}" if active else ""})
        if self.metrics is not None:
            self.metrics.event("error" if active else "recovery", text)

    def _brain_status(self, ok: bool, detail: str) -> None:
        if ok == self._brain_ok:
            return
        self._brain_ok = ok
        if self.metrics is not None:
            self.metrics.event("recovery" if ok else "error", "Claude reachable again" if ok else f"Claude unreachable ({detail})")
        self._emit("brain", value={"ok": ok, "detail": detail})
        self.log("Claude is reachable again." if ok else f"Claude is unreachable ({detail}).")

    # -- long utterances: a pause in the middle of a thought should not trigger an answer ------------
    def _unfinished(self, text: str) -> bool:
        t = text.strip()
        if not t:
            return False
        if re.search(r"(?:\.\.\.|…|[-–—,;:])['\")]*$", t):
            return True                                       # a trailing "..." or comma means you are not done
        if re.search(r"[.?!]['\")]*$", t):
            return False
        return len(t.split()) >= 5 or bool(TRAILING.search(t.lower()))

    def _cancel_held(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._held = ""

    CALL_GRACE_S = 10.0                       # after a bare "Hello Doom", the next line is the question even if it is weak or unsure
    CLEAR_MARGIN = 0.15                       # a continuation this far above the unsure line clears doubt carried from a held fragment

    def _respond_or_hold(self, command: str, h) -> None:
        full = (self._held + " " + command).strip() if (self._held and not h.woke) else command
        if self._held and not h.woke:
            self._emit("hold", outcome="merged", window=self.merge_s)      # evidence for the merge-window adjustment
        carried = self._doubt and bool(self._held) and not h.woke
        if carried and not h.typed and getattr(h, "stt_conf", 0.0) >= self.unsure_below + self.CLEAR_MARGIN:
            carried = False                   # the clear second half completes the thought: do not nag about the first half
        self._doubt = carried or (not h.typed and getattr(h, "stt_conf", 1.0) < self.unsure_below)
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
        self._respond(full, self._doubt)

    def _hold_fragment(self, text: str) -> None:
        """A sentence that stopped half way ("Can you open...", "What if we"): wait for the rest, then act on the whole thing."""
        self._cancel_held()
        self._held = text
        self._timer = threading.Timer(self.incomplete_wait_s, self._flush_held)
        self._timer.daemon = True
        self._timer.start()
        self.sm.go("POSSIBLE_THINKING_PAUSE", "unfinished sentence")

    def _flush_held(self) -> None:
        text, self._timer = self._held, None
        if not text:
            return
        if self.patterns.process(text).incomplete and len(text.split()) < 6:    # a short stub ("Can you open..."): ask once, keep it
            if self.clock() - self._last_go_on > 60 and self.active_until > self.clock():
                self._last_go_on = self.clock()
                self._speak("Go on, I'm listening.", show=False)
            expire = threading.Timer(25.0, lambda t=text: self._expire_fragment(t))
            expire.daemon = True
            expire.start()
            return                                               # never answer or act on half a sentence
        self._emit("hold", outcome="flushed", window=self.merge_s)      # the wait ended with no continuation: answering now
        self._held = ""
        self._respond(text, self._doubt)

    def _expire_fragment(self, text: str) -> None:
        if self._held == text:
            self._held = ""

    def _respond(self, command: str, unsure: bool = False) -> None:
        """Answer without blocking the ears: sentences are spoken as they arrive, a short filler covers slow
        thinking, and a newer utterance (or you talking over it) cancels this answer."""
        self._doubt = False                                    # consumed: a later, clear line must not inherit it
        if unsure:
            if self._clarify_streak >= 2:                      # already asked twice running: asking a third time is nagging
                self._emit("note", text="Still not sure what I heard, so I'm not asking again. Say it again when you're ready.", level="info")
                return
            self._clarify_streak += 1
        else:
            self._clarify_streak = 0
        ack = self._learn_profile(command) if (self.profile is not None and not unsure) else ""     # learning is local: it works with or without the brain
        if ack:                                                # a plain statement about you: confirm it in a few words, no need to ask a model
            self.log(f"{self.persona_key or 'vicktor'}: {ack}")
            self._emit("reply", text=ack, persona=self.persona_key)
            self.conv.assistant_sentence(ack)
            self.conv.reply_done()
            if self.memory is not None and hasattr(self.memory, "observe"):
                self.memory.observe(command)                   # long-term memory may still pick it up, in the background
            self._speak(speech_ready(ack), show=False)
            return
        if self._inflight:                                     # a newer request replaces the one still being thought about
            self.cancel_response()
        self._gen += 1
        gen = self._gen
        self._state("thinking")
        self.conv.reply_start()
        self.sm.go("CLAUDE_PROCESSING", "asked Claude")
        quick = getattr(self.responder, "client", True) is None or (
            hasattr(self.responder, "local") and self.responder.local(command) is not None)
        if quick:                                              # instant local answer: no threads, no waiting
            answer = self.responder.reply(command)
            self.log(f"{self.persona_key or 'vicktor'}: {answer}")
            self._emit("reply", text=answer, persona=self.persona_key)
            self.conv.assistant_sentence(answer)
            self.conv.reply_done()
            self._speak(speech_ready(answer), show=False)
            return
        if self.usage is not None:                              # Claude gets text only; count it, and honour the daily cap you set
            if not self.usage.allowed("claude"):
                self.log("(daily Claude limit reached)")
                self.responder.skip_claude_next = True          # the local backup answers, or he says why he cannot
            else:
                self.usage.record("claude", "requests", 1, cloud=True)
                self._emit("privacy", value=self.privacy_fn() if self.privacy_fn else {"usage": self.usage.summary()})
        if unsure and hasattr(self.responder, "unsure_next"):
            self.responder.unsure_next = True                   # Claude is told to ask 'Did you mean…?' rather than guess
        if self.memory is not None and hasattr(self.memory, "observe"):
            self.memory.observe(command)                        # background, only when you are quiet; never on the speaking path
        routed: list = []
        norm_cmd = re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", command.lower())).strip()
        cap = sentence_cap(command) or (DOOM_DEFAULT_CAP if self.persona_key == "doom" and not DETAIL.search(command.lower()) else 0)
        # "in one sentence" is a limit, not a hint; Doom's plain answers are short unless you ask for detail
        stream = (self.responder.reply_stream(command) if hasattr(self.responder, "reply_stream")
                  else iter([self.responder.reply(command)]))
        q: "queue.Queue" = queue.Queue()
        END = object()
        self._inflight = True

        def pump() -> None:
            t_pump, got, sent_count = self.clock(), False, 0
            try:
                for sent in stream:
                    if cap and sent_count >= cap and not ACTION_LINE.match(sent.strip()):
                        break                                          # the answer is as long as you asked for
                    if not got and self.metrics is not None:
                        got = True
                        self.metrics.record("claude_first", self.clock() - t_pump)
                    m = ACTION_LINE.match(sent.strip())
                    if m:                                              # Claude chose an allowlisted action: not for speaking
                        routed.append(m.group(1).strip(" .\"'"))
                        continue
                    if routed:
                        continue                                       # ignore any chatter after the action line
                    parts = split_sentences(sent)
                    if cap and sent_count + len(parts) > cap:          # a chunk can hold several sentences: keep only what fits
                        keep = " ".join(parts[:max(0, cap - sent_count)]).strip()
                        if keep:
                            q.put(keep)
                        break
                    q.put(sent)
                    sent_count += len(parts)
            except Exception as e:
                q.put(f"Something went wrong: {type(e).__name__}.")
            finally:
                q.put(END)
            if routed and self._gen == gen:
                self._routed_from = norm_cmd
                self._inflight = False
                self._claude_routed(routed[0])

        threading.Thread(target=pump, daemon=True, name="reply").start()

        def sentences():
            first, finished = True, False
            try:
                while True:
                    try:
                        item = q.get(timeout=self.filler_delay if first else 30)
                    except queue.Empty:
                        if self._gen != gen:                         # stopped / superseded while waiting: say nothing
                            return
                        if first:                                   # thinking: say something short, keep waiting
                            first = False
                            yield self.responder.phrase("wait", "One moment.")
                            continue
                        return
                    first = False
                    if item is END or self._gen != gen:
                        finished = item is END and self._gen == gen
                        return
                    self.log(f"{self.persona_key or 'vicktor'}: {item}")
                    self._emit("reply", text=item, persona=self.persona_key, partial=True)      # the screen shows it as written (code, links)
                    self.conv.assistant_sentence(item)
                    self.sm.go("RESPONSE_STREAMING", "first words")
                    spoken = speech_ready(item)                                              # the ear gets it as a person would say it
                    if spoken:
                        yield spoken
            finally:
                if finished:
                    self.conv.reply_done()
                if self._gen == gen:
                    self._inflight = False
                try:
                    stream.close()
                except Exception:
                    pass

        self.speaker.say_stream(sentences(), block=False)
        self._resume_at = self.clock() + 0.5

    def _expire_pending(self, act) -> None:
        if self.pending is not None and self.pending[0] is act and self.clock() >= self.pending[1]:
            self.pending = None
            self._emit("pending", value=None)

    def _run(self, act, h) -> None:
        self.sm.go("TASK_EXECUTION", act.kind)
        result = self.automation.execute(act)
        self._emit("action", kind=act.kind, describe=act.describe, result=result)
        if act.kind in ("agent_task", "self_improve", "daie_develop", "daie_test", "daie_deploy") and result.startswith("On it"):
            self._emit("task", value={"status": "running", "text": act.params.get("task") or act.params.get("request") or "improving myself"})
        if act.kind in ("learn", "forget") and hasattr(self.responder, "warm"):
            threading.Thread(target=self.responder.warm, daemon=True).start()      # new lessons = new instructions: re-prime
        shown = {k: ("<not logged>" if act.kind in ("remember", "correct_memory") and k == "text" else v) for k, v in act.params.items()}
        if self.memory is not None and act.kind in ("remember", "forget_memory", "forget_all_memories", "correct_memory"):
            self._emit("memory", value={"count": self.memory.count()})
        spoken_result = result.split("\n", 1)[0]               # a list (file results) is for the screen; only its first line is spoken or logged
        self.log(f"action: {act.kind} {shown} -> {spoken_result}")
        if self.audit:
            self.audit.write("action", kind=act.kind, params=shown, risk=act.risk,
                             speaker=h.speaker, persona=self.persona_key, result=spoken_result)
        if result:
            self._speak(f"{self.responder.phrase('ack', 'Done.')} {spoken_result}", show=False)
        self.active_until = self.clock() + self.follow_window

    def reminder_due(self, text: str) -> None:
        """A reminder you asked for has come due. Spoken if he is already talking with you; otherwise shown quietly (and as a
        macOS notification), so a reminder never breaks the silence you asked for with 'stop'."""
        self.log(f"reminder: {text}")
        self._emit("note", text=f"Reminder: {text}", level="warn")
        if self.audit:
            self.audit.write("reminder_due", text=text)
        if self.active_until > self.clock() and not self.mode.quiet_notifications:
            self._speak(f"Reminder: {text}")
        else:
            safe = re.sub(r'[^A-Za-z0-9 .,:!?\'-]', "", text)[:120]
            try:
                subprocess.run(["osascript", "-e", f'display notification "{safe}" with title "Vicktor reminder"'],
                               capture_output=True, timeout=10, check=False)
            except Exception:
                pass

    def _notify(self, text: str) -> None:
        """A background job (coding agent) finished: tell the user, in the current persona."""
        self.log(f"agent: {text}")
        self._emit("task", value={"status": "done", "text": text})
        if self.audit:
            self.audit.write("agent_done", summary=text)
        if self.active_until > self.clock() and not self.mode.quiet_notifications:   # never break the silence after 'stop'
            self._speak(f"{self.responder.phrase('ack', 'Done.')} {text}")

    def go_silent(self) -> None:
        self._last_text = ""                      # after 'stop', the next "Hello …" is always a fresh call
        """Strictly stop: no more speech, no pending answer, no held fragment; wake only on 'Hello Vicktor/Doom'."""
        self._cancel_held()
        busy = self._inflight or self.speaker.is_speaking
        cut = self.conv.reply_interrupted()
        self.cancel_response()
        self.pending = None
        self._emit("pending", value=None)
        self.active_until = 0.0
        self.sm.go("SESSION_SUSPENDED", "stop")
        self._state("standby")
        if busy or cut:
            self._emit("note", text="Stopped: that reply was cut off.", level="warn")
        self.log("(stopped: silent until you say 'Hello Vicktor' or 'Hello Doom')")

    def emergency_stop(self) -> None:
        self.go_silent()

    def _speak(self, text: str, show: bool = True) -> None:
        if show:
            self._emit("reply", text=text, persona=self.persona_key)      # always on screen too: a missing speaker never means no answer
        self.speaker.say(text, block=False)
        self._resume_at = self.clock() + 0.5

    def run(self) -> None:
        self.listener.run()

    def stop(self) -> None:
        self.listener.stop()
        self.speaker.stop()
