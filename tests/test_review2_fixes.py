"""Second console review: a weak 'yes' or a remark must not write memory, reported speech is not a fact about you,
a quickly sent second message is not lost, a greeting then a question is one request, 'one sentence' means one."""
import dataclasses
import time

import pytest

from backend.memory.profile import OwnerProfile
from backend.voice.assistant import _mostly_non_latin, sentence_cap, split_sentences
from tests.test_automation import H, build
from tests.test_conversation import Spy, ask, talk


def _said(spk):
    return " ".join(x[-1] if isinstance(x, tuple) else x for x in spk.said)


# ---------------------------------------------------------------- 1: model-chosen actions
def routed(tmp_path, said, phrase, score=0.9, typed=False):
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    a.gated = True
    h = dataclasses.replace(H("Doom yes"), speaker_score=score, typed=typed)
    a._last_h, a._routed_from = h, said
    a._claude_routed(phrase)
    return a, spk, mac


def test_a_yes_never_becomes_a_memory_even_from_your_own_voice(tmp_path):
    for phrase in ("remember that always keep answers short", "take a note saying always keep answers short"):
        a, spk, mac = routed(tmp_path, "yes", phrase)
        assert mac.done == [], phrase


def test_an_explicit_save_request_still_works_when_the_voice_is_clear(tmp_path):
    a, spk, mac = routed(tmp_path, "please remember that i like short answers", "remember that i like short answers")
    assert mac.done == ["learn"]


def test_a_weakly_matched_voice_cannot_trigger_a_model_chosen_action(tmp_path):
    a, spk, mac = routed(tmp_path, "open safari please", "open safari", score=0.31)
    assert mac.done == [] and any("recognise your voice" in s for s in spk.said)


def test_typed_text_and_read_only_actions_are_not_blocked_by_the_voice_check(tmp_path):
    assert routed(tmp_path, "open safari", "open safari", score=0.0, typed=True)[2].done == ["open_app"]
    assert routed(tmp_path, "what's the git status", "git status", score=0.31)[2].done == ["git_status"]


# ---------------------------------------------------------------- 2: reported speech is not learned
def test_what_someone_else_says_is_not_a_fact_about_you(tmp_path):
    pf = OwnerProfile(tmp_path / "m.db")
    for line in ("My friend says Victor is nicer.", "My brother thinks Doom is scarier.", "My boss told me the deadline is Friday."):
        assert pf.learn(line, "typed") == [] or all(not c.get("ok") for c in pf.learn(line, "typed")), line
    assert pf.count() == 0
    pf.learn("My laptop is a MacBook Pro", "typed")
    assert pf.count() == 1                                  # a real statement about you is still learned


# ---------------------------------------------------------------- 4: greeting, pause, question
def test_the_question_after_a_bare_greeting_is_answered_even_if_weak_but_not_forever(tmp_path):
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    a.gated, a.low_match = True, 0.5
    weak = dataclasses.replace(H("open safari"), speaker_status="uncertain", speaker_score=0.35, stt_conf=0.3, woke=False)
    a.handle(H("Hello Doom"))
    t[0] += 3
    a.handle(weak)
    assert mac.done == ["open_app"]                           # inside the 10 s grace after the bare call

    t2 = [0.0]
    b, spk2, mac2 = build(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, t2)
    b.gated, b.low_match = True, 0.5
    b.handle(H("Hello Doom"))
    t2[0] += 11
    b.handle(weak)
    assert mac2.done == []                                    # after the grace, the old protection against TV and strangers applies


# ---------------------------------------------------------------- smaller items
@pytest.mark.parametrize("text,n", [("Who are you, in one sentence?", 1), ("explain it in two sentences", 2), ("answer in a single sentence", 1),
                                    ("tell me about doom", 0), ("one sentence at a time please", 1)])
def test_sentence_cap(text, n):
    assert sentence_cap(text) == n


def test_split_sentences_and_non_latin_detection():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert _mostly_non_latin("नमस्ते आप कैसे हैं") and not _mostly_non_latin("hello there") and not _mostly_non_latin("ok")


def test_in_one_sentence_gives_one_sentence_even_if_the_model_runs_on():
    a, spk, spy = talk(Spy(parts=("Recursion is a function calling itself. ", "It needs a base case. ", "Otherwise it never ends.")))
    ask(a, spk, "Doom, explain recursion in one sentence")
    for _ in range(100):                                          # the reply is spoken from a worker thread
        if "calling itself" in _said(spk):
            break
        time.sleep(0.02)
    time.sleep(0.2)                                               # long enough for a second sentence to show up if the cap failed
    said = _said(spk)
    assert "calling itself" in said and "base case" not in said and "never ends" not in said, said


def test_without_a_cap_the_whole_answer_is_spoken():
    a, spk, spy = talk(Spy(parts=("Recursion is a function calling itself. ", "It needs a base case.")))
    ask(a, spk, "Doom, explain recursion")
    for _ in range(100):
        if "base case" in _said(spk):
            break
        time.sleep(0.02)
    assert "base case" in _said(spk)


def test_other_scripts_get_an_honest_english_only_reply(tmp_path):
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    a.active_until = 1e6
    a.handle(dataclasses.replace(H("नमस्ते आप कैसे हैं"), typed=True))
    assert any("only understand English" in s for s in spk.said)
