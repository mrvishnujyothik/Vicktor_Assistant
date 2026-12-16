"""Risky confirmations: strong voice match, protected apps refused up front, no fragment or negation ever becomes an action."""
import time

from backend.automation.intents import parse
from backend.voice.listener import Heard
from tests.test_automation import build, ctl, H


def yes(score, text="yes"):
    return Heard(text, False, "", 1.0, 0.1, 0.1, "owner", score, "verified")


def test_a_weak_yes_never_runs_a_risky_action_but_keeps_the_question_open(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.gated = True
    a.handle(H("Vicktor close safari"))
    t[0] += 2; a.handle(yes(0.25))                               # the review's case: a 0.25 "yes" must never trigger an action
    assert mac.done == [] and a.pending is not None
    assert "didn't recognise your voice" in spk.said[-1]
    t[0] += 2; a.handle(yes(0.70))                               # a clear yes then works
    assert mac.done == ["quit_app"]
    log = (tmp_path / "audit.log").read_text()
    assert "confirm_rejected" in log and "confirm_accepted" in log        # both decisions are audited


def test_a_yes_between_chat_and_confirm_thresholds_is_refused(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.gated = True
    a.handle(H("Vicktor close safari")); t[0] += 1
    a.handle(yes(0.45))                                          # fine for chat (>= 0.40), not for quitting an app
    assert mac.done == []


def test_protected_app_is_refused_at_once_with_no_yes_no_question(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    c = ctl(tmp_path); c._apps.append("Activity Monitor")
    mac.protected_reason = c.protected_reason
    a.handle(H("Vicktor close activity monitor"))
    assert a.pending is None and mac.done == []
    assert "protected" in spk.said[-1] and "Shall I" not in spk.said[-1]
    a.handle(H("Vicktor close activity monitor"))
    assert a.pending is None                                     # asking again does not loop back to "shall I quit?"


def test_a_different_request_drops_the_open_question_and_says_so(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.handle(H("Vicktor close safari")); t[0] += 2
    a.handle(H("what time is it"))
    time.sleep(0.2)
    assert a.pending is None and mac.done == []
    assert any("won't" in s for s in spk.said)


def test_natural_answers_are_understood():
    from backend.automation.intents import NO, YES
    for ok in ("go ahead", "do it", "sounds good", "yes please", "absolutely"):
        assert YES.match(ok), ok
    for no in ("never mind", "not now", "leave it", "hold on", "no thanks", "forget it"):
        assert NO.match(no), no


def test_negations_never_become_actions():
    for phrase in ("not taking any action", "don't open it", "do not close safari", "no, close it", "never mind open safari"):
        assert parse(phrase) is None, phrase
    assert parse("open safari").kind == "open_app"               # affirmative ones still work
    assert parse("stop the music").kind == "media"


def test_assistant_names_and_cut_off_words_are_never_apps(tmp_path):
    for phrase in ("open doom", "open vicktor", "open do", "quit bot", "launch the assistant", "close victor"):
        assert parse(phrase) is None, phrase
    c = ctl(tmp_path)
    assert c.find_app("do") is None and c.find_app("vi") is None  # too short to be a real app name
    assert c.find_app("safari") == "Safari"


def test_mode_switch_is_handled_before_any_app_launch(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.handle(H("Vicktor switch to doom")); time.sleep(0.2)
    assert mac.done == []                                        # no app was asked about; the switch went to the persona code


def test_start_of_a_sentence_is_kept_by_the_preroll():
    import numpy as np
    from backend.voice.vad import FRAME, Segmenter
    loud, quiet = np.ones(FRAME, dtype=np.float32), np.zeros(FRAME, dtype=np.float32)
    seg = Segmenter(lambda f: float(f.max()), threshold=0.5, start_frames=3, end_silence_ms=300)
    clips = [c for f in [quiet] * 20 + [loud] * 12 + [quiet] * 12 if (c := seg.feed(f)) is not None]
    assert len(clips) == 1
    clip = clips[0]
    lead = int(np.argmax(clip > 0.5)) / FRAME                      # frames of audio kept from before the first loud sample
    assert lead == 12                                              # 450 ms window minus the 3 frames needed to detect speech = 360 ms


def test_i_need_vicktor_is_a_switch_not_a_cut_off_sentence(tmp_path):
    from backend.voice.assistant import SWITCH
    for phrase in ("I need Vicktor", "give me doom", "i want victor", "bring me doom"):
        assert SWITCH.match(phrase.lower()), phrase


def test_unsure_reason_is_in_words():
    from backend.voice.assistant import Assistant
    h = Heard("x", False, "", 1.0, 0.1, 0.1, "owner", 0.9, "verified", stt_conf=0.3, quality="low", models_agree=False,
              audio={"rms_dbfs": -50.0})
    why = Assistant.unsure_reason(h)
    assert "disagreed" in why and "quiet" in why


def test_quiet_mic_and_high_unsure_rate_warn_once(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    from backend.api.events import EventBus
    a.bus = EventBus()
    for i in range(12):
        a._utterance({"outcome": "heard", "quality": "low" if i < 5 else "ok", "audio": {"rms_dbfs": -52.0}, "text": "x"})
    notes = [e["text"] for e in a.bus.history if e["type"] == "note"]
    assert sum("quietly" in n for n in notes) == 1 and sum("unsure" in n for n in notes) == 1      # each warns once, not on every line
