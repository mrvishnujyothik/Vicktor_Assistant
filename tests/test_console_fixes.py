"""Bugs found by reviewing the console: a mention of a name is not a call, a clear continuation is not 'unsure',
a stale topic expires, and a few messages read wrongly."""
import dataclasses

import pytest

from backend.intelligence.conversation import ConversationState
from backend.voice.wake_word import match_persona
from tests.test_automation import H, build


@pytest.mark.parametrize("text", ["I knew it switched to Victor.", "Switched to Doom.", "She said Doom.", "He thought it was Vicktor."])
def test_a_sentence_that_reports_a_name_does_not_call_it(text):
    assert match_persona(text) is None, text


@pytest.mark.parametrize("text,key", [("How are you, Doom?", "doom"), ("So, Doom.", "doom"), ("Switch to Vicktor.", "vicktor"),
                                      ("Hello Doom", "doom"), ("Doom, open safari", "doom"), ("Can you switch to Doom?", "doom")])
def test_real_calls_still_wake(text, key):
    m = match_persona(text)
    assert m and m[2] == key, text


def test_mentioning_a_name_does_not_switch_the_voice(tmp_path):
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    a.handle(H("Hello Doom"))
    assert a.persona_key == "doom"
    a.handle(H("I knew it switched to Victor."))
    assert a.persona_key == "doom"
    a.handle(H("Switched to Doom."))
    assert a.persona_key == "doom"


def _spy(a):
    seen = []
    a._respond = lambda cmd, unsure=False: seen.append((cmd, unsure))
    return seen


def test_respond_consumes_the_doubt_flag(tmp_path):
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    a._doubt = True
    a._respond("tell me about the weather", True)
    assert a._doubt is False


def test_a_clear_continuation_clears_doubt_carried_from_a_held_fragment_but_a_weak_one_keeps_it(tmp_path):
    for conf, expected in ((0.73, False), (0.58, True)):
        t = [0.0]
        a, spk, mac = build(tmp_path, t)
        seen = _spy(a)
        a.merge_s = 0.0
        a._doubt, a._held = True, "i was thinking about the plan and"
        a._respond_or_hold("how are you with that", dataclasses.replace(H("how are you with that?"), woke=False, stt_conf=conf))
        assert seen and seen[-1][1] is expected, (conf, seen)


def test_a_topic_nobody_touched_for_ten_minutes_does_not_describe_the_next_conversation():
    from backend.intelligence.conversation import SpeechPatternProcessor as PatternEngine
    now = [0.0]
    cs = ConversationState(clock=lambda: now[0])
    P = PatternEngine()
    cs.user_turn(P.process("show self improvement status please"))
    assert cs.topic and "self improvement" in cs.topic.title
    now[0] += 60
    cs.user_turn(P.process("what is the weather like today"))
    assert "self improvement" in cs.topic.title                      # still the same conversation a minute later
    now[0] += 601
    cs.user_turn(P.process("tell me about the new movie plan"))
    assert cs.topic and "movie" in cs.topic.title


def test_copy_reads_correctly():
    from backend.system.scheduler import Scheduler
    from backend.system.daie_state import DaieSettings
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())

    class K:
        def is_on(self): return False
    sch = Scheduler(DaieSettings(d / "s.json"), K(), lambda: False, lambda: (False, "No policy at /x/.doom-policy (see docs/BOUNDARIES.md)."),
                    [], type("E", (), {"all": lambda s: []})(), d / "st.json", d / "dg")
    assert ".." not in sch.status_text()
