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


# ---------------------------------------------------------------- third round: waits, fragments, Doom's answers, live settings, talk-over
def test_unfinished_sentences_wait_but_finished_ones_do_not(tmp_path):
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    for text in ("I want you to always", "so what I was saying is", "and then...", "well\u2026", "I was thinking about the plan,", "keep answers short and"):
        assert a._unfinished(text), text
    for text in ("What time is it?", "Open Safari.", "Thanks!", "yes"):
        assert not a._unfinished(text), text


def test_the_shipped_pauses_are_the_longer_ones():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "voice_settings.yaml").read_text())
    assert cfg["end_silence_ms"] >= 600 and cfg["merge_window_s"] >= 2.0


def test_doom_is_told_to_answer_briefly_and_not_open_with_a_flourish():
    from backend.intelligence.personas import DOOM
    assert "one or two sentences by default" in DOOM.system and "ceremonial" in DOOM.system
    assert DOOM.phrases["time"] == "It is {t}." and DOOM.phrases["date"] == "Today is {d}."


def test_doom_plain_answers_are_capped_but_detail_requests_are_not():
    a, spk, spy = talk(Spy(parts=("One point. ", "Second point. ", "Third point. ", "Fourth point. ", "Fifth point.")))
    a.set_persona("doom")
    ask(a, spk, "Doom, what is a firewall")
    for _ in range(100):
        if "Third point" in _said(spk):
            break
        time.sleep(0.02)
    time.sleep(0.2)
    said = _said(spk)
    assert "Third point" in said and "Fourth point" not in said, said
    a2, spk2, spy2 = talk(Spy(parts=("One point. ", "Second point. ", "Third point. ", "Fourth point. ", "Fifth point.")))
    a2.set_persona("doom")
    ask(a2, spk2, "Doom, explain a firewall in detail")
    for _ in range(100):
        if "Fifth point" in _said(spk2):
            break
        time.sleep(0.02)
    assert "Fifth point" in _said(spk2)


def test_doom_is_given_the_live_settings_to_quote(tmp_path):
    from backend.system.capabilities import Registry
    reg = Registry([], tmp_path / "c.json", settings=lambda: "end-of-speech pause 700 ms; unfinished-sentence wait 2.0 s")
    block = reg.prompt_block()
    assert "read live from the program" in block and "700 ms" in block and "you CAN see them" in block
    assert "read live" not in Registry([], tmp_path / "d.json").prompt_block()


def test_adapter_default_follows_the_config_value(tmp_path):
    from backend.system.adaptation import Adapter
    from backend.system.daie_state import DaieSettings
    from backend.system.evolution import EvolutionLog
    from backend.system.telemetry import Telemetry
    ad = Adapter(Telemetry(tmp_path / "t.db"), DaieSettings(tmp_path / "s.json"), EvolutionLog(tmp_path / "e.jsonl"), tmp_path / "a.json",
                 defaults={"merge_window_s": 2.0})
    assert ad.current("merge_window_s") == 2.0


def test_talk_over_can_be_set_from_the_console(tmp_path):
    from fastapi.testclient import TestClient
    from backend.api.events import EventBus
    from backend.api.server import create_app
    from tests.test_api import TOKEN, Ctl
    ctl = Ctl()
    ctl.ui_set_barge_in = lambda on: ctl.calls.append(("barge", on))
    c = TestClient(create_app(EventBus(), ctl, TOKEN, dist=tmp_path))
    h = {"X-Vicktor-Token": TOKEN}
    assert c.post("/api/talkover", json={"on": False}).status_code == 401
    assert c.post("/api/talkover", json={"on": False}, headers=h).json() == {"ok": True, "on": False}
    assert ("barge", False) in ctl.calls


def test_the_assistant_applies_and_announces_the_talk_over_change(tmp_path):
    from backend.api.events import EventBus
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    a.bus = EventBus()
    a.bus.emit("devices", value={"mic": "m", "duplex": True})
    a.ui_set_barge_in(False)
    assert a.barge_in is False and a.bus.state["devices"] == {"mic": "m", "duplex": False}


# ---------------------------------------------------------------- plain-code answers and gates (no tokens)
def test_simple_sums_are_answered_by_code_not_claude():
    from backend.intelligence.response_generator import Responder
    r = Responder(client=None, persona="vicktor")
    assert r.local("what is 2 plus 2") == "4."
    assert r.local("10 minus 3?") == "7."
    assert r.local("what's 6 times 7") == "42."
    assert r.local("9 divided by 4") == "2.25."
    assert "zero" in r.local("5 divided by 0")
    assert r.local("explain two plus two in a story") is None


def test_a_stock_phrase_at_a_weak_match_is_dropped_even_mid_conversation_but_a_strong_one_is_kept(tmp_path):
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    a.active_until = 1e6
    weak = dataclasses.replace(H("Thank you."), speaker_status="uncertain", speaker_score=0.34, woke=False)
    strong = dataclasses.replace(H("Thank you."), speaker_status="verified", speaker_score=0.8, woke=False)
    a.handle(weak)
    assert spk.said == []
    a.handle(strong)
    assert spk.said != []


def test_the_shipped_daily_claude_cap_is_set():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "voice_settings.yaml").read_text())
    assert cfg["providers"]["limits"]["claude"] == 50


# ---------------------------------------------------------------- distance test scoring
def _rows(d, wers, speech=-30.0, quality="ok", score=None):
    return [{"distance": d, "ref": "Hello, Vicktor.", "text": "x" if quality != "rejected" else "", "wer": w, "quality": quality,
             "speech_dbfs": speech, "score": score, "status": "verified" if (score or 0) >= 0.4 else "unknown",
             "expects_wake": True, "woke": w == 0} for w in wers]


def test_distance_grades_and_reach():
    from backend.voice.distance import reach, summarise
    rows = _rows(1, [0, 0, 0, 0]) + _rows(3, [0, 0, 0.5, 0.5]) + _rows(5, [1.0, 1.0, 0.5, 1.0])
    s = summarise(rows, {1: -60.0, 3: -58.0, 5: -55.0})
    assert [x["grade"] for x in s] == ["reliable", "marginal", "unreliable"]
    assert s[0]["snr_db"] == 30.0 and s[0]["exact"] == 4 and s[0]["wake_hits"] == 4
    assert reach(s) == 1


def test_a_far_distance_never_counts_as_reach_if_a_nearer_one_failed():
    from backend.voice.distance import reach, summarise
    rows = _rows(1, [0, 0]) + _rows(3, [1.0, 1.0]) + _rows(5, [0, 0])
    assert reach(summarise(rows, {})) == 1                      # 5 m looks fine but 3 m did not: do not claim 5


def test_missed_speech_is_counted_and_nothing_reliable_is_reported_honestly():
    from backend.voice.distance import format_report, summarise
    s = summarise(_rows(2, [1.0, 1.0, 1.0, 1.0], quality="rejected", speech=-52.0), {2: -58.0})
    assert s[0]["missed"] == 4 and s[0]["grade"] == "unreliable"
    rep = format_report(s)
    assert "not even the nearest" in rep and "very quiet speech" in rep or "above the room noise" in rep


def test_advice_points_at_the_measured_cause():
    from backend.voice.distance import advice, summarise
    quiet = summarise(_rows(5, [1.0] * 4, speech=-50.0), {5: -52.0})            # SNR 2 dB
    assert "above the room noise" in advice(quiet)[0]
    clean_but_echoey = summarise(_rows(5, [1.0] * 4, speech=-25.0), {5: -60.0})  # loud and clean, yet wrong words
    assert "echo" in advice(clean_but_echoey)[0]
    weak_voice = summarise(_rows(5, [1.0] * 4, speech=-25.0, score=0.2), {5: -60.0})
    assert any("Re-enrol" in t for t in advice(weak_voice))


# ---------------------------------------------------------------- local-only mode: nothing may start Claude
def test_local_only_blocks_every_claude_launch(monkeypatch, tmp_path):
    from backend.automation.agent_runner import AgentRunner
    from backend.system import claude_switch
    monkeypatch.setenv("VICKTOR_LOCAL_ONLY", "1")
    started = []
    ar = AgentRunner(popen=lambda *a, **k: started.append(a), runs_dir=tmp_path)
    said = []
    assert ar.start("fix the tests", tmp_path, said.append) is True
    assert started == [] and "switched off" in said[0]
    with pytest.raises(claude_switch.ClaudeOff):
        claude_switch.guard()
    from backend.system.research import claude_ask
    with pytest.raises(claude_switch.ClaudeOff):
        claude_ask("hi", tmp_path, popen=lambda *a, **k: started.append(a))
    assert started == []
    monkeypatch.delenv("VICKTOR_LOCAL_ONLY")
    claude_switch.guard()                                          # off again: no error


def test_the_local_brain_answers_without_claude(monkeypatch):
    from backend.intelligence.response_generator import Responder

    class Local:
        def available(self): return True
        def stream(self, model, system, messages):
            yield "A firewall filters network traffic."

    monkeypatch.setenv("VICKTOR_LOCAL_ONLY", "1")
    r = Responder(brain="local", persona="doom")
    assert r.client is None and not r.uses_claude                 # no Claude client was even built
    r.backup, r.backup_name = Local(), "qwen3.5:2b"
    assert r.use_local_brain() is True and r.local_brain and not r.uses_claude
    assert "firewall" in " ".join(r.reply_stream("what is a firewall"))
    r2 = Responder(brain="local")
    r2.backup = type("Gone", (), {"available": lambda self: False})()
    assert r2.use_local_brain() is False and r2.client is None


def test_the_local_model_gets_a_short_instruction_and_only_recent_turns(monkeypatch):
    from backend.intelligence.response_generator import Responder
    seen = {}

    class Local:
        def available(self): return True
        def stream(self, model, system, messages):
            seen["system"], seen["n"] = system, len(messages)
            yield "Fine."

    monkeypatch.setenv("VICKTOR_LOCAL_ONLY", "1")
    r = Responder(brain="local", persona="doom")
    r.backup, r.backup_name = Local(), "qwen3.5:2b"
    assert r.use_local_brain()
    r.history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}", "n": i} for i in range(30)]
    list(r.reply_stream("tell me something about dns"))
    assert len(seen["system"]) < 500 and "Doom" in seen["system"] and "one or two short sentences" in seen["system"]
    assert seen["n"] <= 7


# ---------------------------------------------------------------- instant commands: no model needed
@pytest.mark.parametrize("said,name", [("scroll down", "scroll_down"), ("Scroll up please", "scroll_up"), ("zoom in", "zoom_in"),
                                       ("new tab", "new_tab"), ("go back", "go_back"), ("reload the page", "reload"),
                                       ("find on this page", "find_on_page"), ("undo that", "undo")])
def test_instant_shortcuts_are_recognised(said, name):
    from backend.automation.intents import SAFE, parse
    a = parse(said)
    assert a and a.kind == "shortcut" and a.params["name"] == name and a.risk == SAFE


def test_longer_sentences_are_not_taken_for_shortcuts():
    from backend.automation.intents import parse
    for said in ("go back to the inbox and reply", "why did the page scroll down", "find my notes on this page of history",
                 "undo the last upgrade", "zoom in on the second quarter numbers"):
        a = parse(said)
        assert a is None or a.kind != "shortcut", said


def test_every_shortcut_has_a_key_press_and_terminals_are_refused(tmp_path):
    from backend.automation.intents import _SHORTCUTS
    from backend.automation.mac_controller import MacController
    assert set(MacController.SHORTCUTS) == set(_SHORTCUTS)
    assert not any("return" in k.lower() or "key code 36" in k for k, _ in MacController.SHORTCUTS.values())
    pressed = []
    mac = MacController.__new__(MacController)
    mac._osa = pressed.append
    mac._front_app = lambda: "Terminal"
    assert "won't" in mac.do_shortcut("undo") and pressed == []
    mac._front_app = lambda: "Safari"
    assert mac.do_shortcut("new_tab") == "New tab." and 'keystroke "t"' in pressed[0]
