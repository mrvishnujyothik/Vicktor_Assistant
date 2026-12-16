import numpy as np

from backend.voice.noise_filter import RepeatGate, internally_repeated, is_hallucination, too_quiet
from backend.voice.speech_to_text import WhisperSTT
from backend.api.events import EventBus
from tests.test_responsiveness import H, SlowClaude, build


def with_bus(**cfg):
    a, spk = build(SlowClaude(), strict_activation=True, **cfg)
    a.bus = EventBus()
    return a, spk, a.bus


def heard_events(bus):
    return [e for e in bus.snapshot()["history"] if e["type"] == "heard"]


def test_stock_phrases_loops_and_quiet_audio_are_filtered():
    for t in ("Thank you.", "We'll see you in the next video.", "Subtitles by the Amara.org community", "you", "  "):
        assert is_hallucination(t), t
    assert not is_hallucination("Hello Vicktor") and not is_hallucination("open Safari")
    assert internally_repeated("We have a lot of work to do. We have a lot of work to do. We have a lot of work to do.")
    assert not internally_repeated("Yes. Yes. Open Safari.")
    assert too_quiet(np.full(16000, 1e-4, np.float32)) and not too_quiet(np.full(16000, 0.05, np.float32))


def test_tv_repeating_itself_is_dropped_after_two_times():
    t = [0.0]; g = RepeatGate(window_s=60, clock=lambda: t[0])
    assert [g.repeated("VAPT, API.") for _ in range(4)] == [False, False, True, True]
    t[0] += 120
    assert g.repeated("VAPT, API.") is False                       # a minute later it is fresh again


def test_junk_never_reaches_the_transcript_but_real_speech_does():
    a, spk, bus = with_bus()
    for phrase in ("Thank you.", "See you in the next video.", "VAPT, API.", "VAPT, API.", "VAPT, API.", "VAPT, API."):
        a.handle(H(phrase))
    texts = [e["text"] for e in heard_events(bus)]
    assert "Thank you." not in texts and texts.count("VAPT, API.") == 2
    a.handle(H("what is the weather going to be like"))
    assert heard_events(bus)[-1]["text"].startswith("what is the weather")


def test_ignored_lines_say_why():
    a, spk, bus = with_bus()
    a.handle(H("what time is it"))                                  # your voice, but he is in standby
    e = heard_events(bus)[-1]
    assert e["accepted"] is False and e["reason"] == "standby" and e["speaker"] == "owner"
    a.gated = True
    a.handle(H("Hello Vicktor", None, "unknown"))                   # a different voice calls him
    e = heard_events(bus)[-1]
    assert e["accepted"] is False and e["reason"] == "voice"
    a.handle(H("Hello Vicktor"))                                    # you
    e = heard_events(bus)[-1]
    assert e["accepted"] is True and e["reason"] == ""


def test_borderline_score_can_call_him_but_a_stranger_cannot():
    a, spk, bus = with_bus()
    a.gated = True
    a.handle(H("Hello Victor.", None, "uncertain"))                 # "Hello Victor" scored 0.39 in the review
    assert a.active_until > 0 and spk.said                          # woke
    n = len(spk.said)
    a.handle(H("what time is it", None, "uncertain"))               # follow-up right after is still you
    assert len(spk.said) == n + 1
    b, spk2, _ = with_bus()
    b.gated = True
    b.handle(H("Hello Vicktor", None, "unknown"))                   # clearly someone else
    assert b.active_until == 0 and spk2.said == []
    b.handle(H("Hello Vicktor", None, "too_short"))                 # a short call that cannot be verified is still taken as you
    assert b.active_until > 0
    b.handle(H("Hello Vicktor", None, "uncertain"))
    c, spk3, _ = with_bus()
    c.handle(H("stop")); c.handle(H("stop")); c.handle(H("stop"))   # repeated stops must never be filtered out
    assert c.active_until == 0


def test_typed_commands_are_flagged_typed():
    a, spk, bus = with_bus()
    a.ui_text("what time is it")
    e = heard_events(bus)[-1]
    assert e["typed"] is True and e["accepted"] is True


def test_whisper_doubtful_segments_are_dropped():
    class Seg:
        def __init__(self, t, ns, lp): self.text, self.no_speech_prob, self.avg_logprob = t, ns, lp
    class M:
        def transcribe(self, *a, **k): return iter([Seg(" Thank you.", 0.9, -1.0), Seg(" open Safari", 0.05, -0.3), Seg(" garbled", 0.1, -2.0)]), type("I", (), {"language": "en"})()
    w = WhisperSTT.__new__(WhisperSTT); w.language, w.model, w.big, w.retry_below = "en", M(), None, 0.72
    tr = w.transcribe(np.zeros(16000, np.float32))
    assert tr.text == "open Safari" and 0.7 < tr.confidence < 0.8


def test_unsure_clip_gets_a_second_opinion_from_the_bigger_model():
    class Seg:
        def __init__(self, t, lp): self.text, self.no_speech_prob, self.avg_logprob = t, 0.01, lp
    class Fast:
        def transcribe(self, *a, **k): return iter([Seg(" open the pee", -1.0)]), type("I", (), {"language": "en"})()
    class Big:
        def transcribe(self, *a, **k): return iter([Seg(" open the VAPT notes", -0.1)]), type("I", (), {"language": "en"})()
    w = WhisperSTT.__new__(WhisperSTT); w.language, w.model, w.big, w.retry_below = "en", Fast(), Big(), 0.72
    tr = w.transcribe(np.ones(16000, np.float32) * 0.1)
    assert tr.text == "open the VAPT notes" and tr.second_opinion and tr.confidence > 0.8
    w.big = None                                                                      # bigger model not loaded: fast answer stands
    assert w.transcribe(np.ones(16000, np.float32) * 0.1).text == "open the pee"
