"""Shared memory, the 15 voice modes, mood hints (with uncertainty), measured latency, honest Claude outages."""
import time

import numpy as np
import pytest

from backend.api.metrics import Metrics
from backend.automation.intents import parse
from backend.automation.mac_controller import MacController
from backend.intelligence.modes import MODES, Style, mode_prompt, parse_mode, parse_style, speech_rate
from backend.intelligence.mood import audio_features, estimate
from backend.intelligence.response_generator import Responder
from backend.memory.store import MemoryStore
from backend.voice.assistant import Assistant
from backend.voice.audio_manager import AudioManager
from backend.voice.wake_word import match_persona
from tests.test_audio import CFG, EMEET, FakeSD, TR
from tests.test_responsiveness import H, SlowClaude, Spk, settle


class Recorder(SlowClaude):
    """Streaming client that remembers exactly what Claude would have been sent."""
    def __init__(self, **k):
        super().__init__(**k); self.sent = []
    def stream(self, model, system, messages):
        self.sent.append(messages[-1]["content"])
        yield from super().stream(model, system, messages)


class Down:
    def __init__(self): self.calls = 0
    def stream(self, model, system, messages):
        self.calls += 1
        raise ConnectionError("offline")
        yield ""


def make(tmp_path, client=None, **cfg):
    am = AudioManager(dict(CFG, **{**dict(merge_window_s=0.25, incomplete_wait_s=0.3, filler_delay_s=0.2, barge_confirm_s=0.0, strict_activation=False), **cfg}),
                      FakeSD(EMEET, default=(1, 2)), transports=TR)
    spk = Spk(); spk.rate_scale = 1.0; spk.lang_voice = None
    spk.persona = "vicktor"
    r = Responder(client=client, persona="vicktor", address_as="Master Vishnu")
    mem, met = MemoryStore(tmp_path / "m.db"), Metrics()
    mac = MacController(approved_dirs=[tmp_path], memory=mem, run=lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})())
    a = Assistant(am, None, None, spk, r, match_persona, log=lambda *x: None, automation=mac, memory=mem, metrics=met)
    a.active_until = a.clock() + 1e6
    return a, spk, mem, met, r


# ------------------------------------------------------------------ memory store
def test_memory_add_search_update_delete_and_dedupe(tmp_path):
    m = MemoryStore(tmp_path / "m.db")
    a = m.add("Use SQLite for the shared memory", "decision", "vicktor")
    assert a["ok"] and not a["duplicate"]
    assert m.add("use  sqlite for the shared memory!", "decision")["duplicate"]            # duplicate prevention (normalised)
    assert m.count() == 1
    m.add("Piper gives the natural neural voice", "fact")
    hit = m.search("what did we decide about sqlite")
    assert hit and hit[0]["id"] == a["id"]
    assert m.search("zebra quantum") == []
    assert m.update(a["id"], "Use SQLite plus a vector index later")["ok"]
    assert "vector" in m.search("vector")[0]["text"]
    assert m.delete(a["id"]) == 1 and m.count() == 1 and m.delete(9999) == 0
    assert m.delete(None) == 1 and m.count() == 0


@pytest.mark.parametrize("secret", ["my password is hunter2", "api key sk-ant-abcdef1234567890", "card 4111 1111 1111 1111",
                                    "ghp_abcdefghijklmnop1234", "-----BEGIN RSA PRIVATE KEY-----", "the otp is 482913"])
def test_memory_refuses_secrets(tmp_path, secret):
    m = MemoryStore(tmp_path / "m.db")
    assert m.add(secret)["ok"] is False and m.count() == 0
    keep = m.add("harmless note about voice")["id"]
    assert m.update(keep, secret)["ok"] is False


def test_memory_file_is_private(tmp_path):
    p = tmp_path / "sub" / "m.db"
    MemoryStore(p)
    assert oct(p.stat().st_mode & 0o777) == "0o600"


def test_memory_context_block_only_when_relevant(tmp_path):
    m = MemoryStore(tmp_path / "m.db")
    m.add("The Vicktor feature: voice diary with weekly summaries", "idea", "vicktor")
    assert "voice diary" in m.context_block("implement the diary feature")
    assert m.context_block("what time is it") == ""


# ------------------------------------------------------------------ voice commands for memory
def test_memory_intents_parse_and_lessons_still_work():
    assert parse("remember this idea a voice diary app").params["kind"] == "idea"
    assert parse("remember the decision to use sqlite").kind == "remember"
    assert parse("remember that i prefer short answers").kind == "learn"                  # a behaviour preference stays a lesson
    assert parse("what do you remember about piper").params["query"] == "piper"
    assert parse("delete memory 3").params == {"mem_id": 3}
    assert parse("forget all my memories").risk == "confirm"
    assert parse("correct memory 2 to we use sqlite").params["mem_id"] == 2


def test_shared_memory_flows_vicktor_to_doom_and_into_claude(tmp_path):
    cl = Recorder()
    a, spk, mem, met, r = make(tmp_path, cl)
    a.handle(H("Vicktor remember this idea a voice diary with weekly summaries"))
    settle(a, spk)
    assert mem.count() == 1
    a.handle(H("Doom implement the voice diary idea"))                                    # the other assistant, same memory
    settle(a, spk)
    for _ in range(40):                                                                   # wait for the merge window + Claude call, not a fixed nap
        if any("voice diary with weekly summaries" in c for c in cl.sent):
            break
        time.sleep(0.1)
    assert a.persona_key == "doom"
    assert any("voice diary with weekly summaries" in c for c in cl.sent), cl.sent


def test_secret_is_not_stored_nor_logged(tmp_path):
    lines = []
    a, spk, mem, met, r = make(tmp_path, Recorder())
    a.log = lines.append
    a.handle(H("Vicktor remember my password is hunter2"))
    settle(a, spk)
    assert mem.count() == 0 and not any("hunter2" in str(x) for x in lines)
    assert any("won't store" in t for _, t in spk.said)


def test_forget_all_memories_needs_a_spoken_yes(tmp_path):
    a, spk, mem, met, r = make(tmp_path, Recorder())
    mem.add("one note about things"); mem.add("another note about stuff")
    a.handle(H("forget all my memories"))
    assert mem.count() == 2 and a.pending
    a.handle(H("yes"))
    assert mem.count() == 0


# ------------------------------------------------------------------ voice modes
def test_there_are_fifteen_modes_and_each_can_be_spoken():
    assert len(MODES) == 15
    for m in MODES.values():
        assert parse_mode(f"switch to {m.label.lower()} mode") == m.key, m.key
    assert parse_mode("activate deep thinking") == "deep" and parse_mode("enable quiet mode") == "quiet"
    assert parse_mode("speak kannada") == "kannada" and parse_mode("return to normal mode") == "normal"
    assert parse_mode("switch to safari") is None and parse_mode("open safari") is None


def test_mode_changes_behaviour_not_the_brain(tmp_path):
    cl = Recorder()
    a, spk, mem, met, r = make(tmp_path, cl)
    a.handle(H("switch to developer mode"))
    assert a.mode.key == "developer" and a.responder is r
    a.handle(H("explain how dns works"))
    settle(a, spk); time.sleep(0.2)
    assert "Developer" in cl.sent[-1]
    a.handle(H("return to normal mode"))
    assert a.mode.key == "normal"


def test_listening_mode_transcribes_but_never_answers_or_acts(tmp_path):
    cl = Recorder()
    a, spk, mem, met, r = make(tmp_path, cl)
    a.handle(H("switch to listening mode"))
    n = len(spk.said)
    a.handle(H("explain how dns works")); a.handle(H("open safari")); a.handle(H("remember this idea secret plan"))
    settle(a, spk)
    assert len(spk.said) == n and cl.sent == [] and mem.count() == 0
    a.handle(H("stop"))
    assert a.active_until == 0.0                                                          # stop still works in listening mode


def test_secure_mode_asks_before_every_action(tmp_path):
    a, spk, mem, met, r = make(tmp_path, Recorder())
    a.handle(H("switch to secure mode"))
    a.handle(H("open safari"))
    assert a.pending is not None and a.pending[0].kind == "open_app"
    a.handle(H("no"))
    assert a.pending is None


def test_style_commands_and_mood_off(tmp_path):
    assert parse_style("be more concise") == ("length", "concise") and parse_style("speak slowly") == ("pace", "slow")
    assert parse_style("stop analysing my mood") == ("mood", "off") and parse_style("talk normally") == ("reset", "")
    assert parse_style("please explain in detail how the whole thing works under the hood") is None
    a, spk, mem, met, r = make(tmp_path, Recorder())
    a.handle(H("speak slowly"))
    assert spk.rate_scale < 1.0
    a.handle(H("be more concise"))
    assert "concise" in a._context("hello").lower()
    a.handle(H("talk normally"))
    assert spk.rate_scale == 1.0 and a.style.length == ""
    assert speech_rate(1.0, MODES["fast"], Style()) > 1.0 > speech_rate(1.0, MODES["quiet"], Style())


def test_kannada_mode_switches_voice_and_recognition(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.voice.text_to_speech.installed_voices", lambda: {"Soumya"})
    a, spk, mem, met, r = make(tmp_path, Recorder())
    seen = []
    a.listener.stt = type("S", (), {"set_multilingual": lambda s, on: seen.append(on)})()
    a.handle(H("speak kannada"))
    assert spk.lang_voice and spk.lang_voice[0] == "Soumya" and seen[-1] is False       # default: fast English model + Claude reads the phonetic text
    assert "phonetically" in mode_prompt(a.mode, a.style)
    a.am.config["kannada_multilingual_stt"] = True
    a.handle(H("speak kannada"))
    assert seen[-1] is True                                                             # opt-in multilingual Whisper
    a.handle(H("return to normal mode"))
    assert spk.lang_voice is None and seen[-1] is False


def test_quiet_mode_holds_back_background_announcements(tmp_path):
    a, spk, mem, met, r = make(tmp_path, Recorder())
    a.handle(H("enable quiet mode")); n = len(spk.said)
    a._notify("tests finished")
    assert len(spk.said) == n
    a.handle(H("return to normal mode")); n = len(spk.said)
    a._notify("tests finished")
    assert len(spk.said) == n + 1


# ------------------------------------------------------------------ mood
def test_stated_mood_always_wins_and_unclear_is_the_default():
    assert estimate("I'm exhausted").label == "tired" and estimate("I'm exhausted").stated
    m = estimate("I'm not tired, continue normally")
    assert m.label == "calm" and m.hint() == ""
    assert estimate("what time is it").label == "unclear" and estimate("what time is it").hint() == ""


def test_inferred_mood_is_tentative_and_capped():
    m = estimate("why isn't this working again, ugh, still broken, so annoying")
    assert m.label in ("frustrated", "angry") and not m.stated and m.confidence <= 0.6
    assert "estimate, not a fact" in m.hint()


def test_audio_cues_shift_the_estimate_relative_to_your_own_baseline():
    fast_loud = {"rms": 0.2, "wps": 4.5, "pitch_cv": 0.2, "secs": 2.0}
    assert estimate("check this now", feats=fast_loud, baseline={"rms": 0.06, "wps": 2.6, "pitch_cv": 0.18}).label in ("urgent", "angry")
    slow_flat = {"rms": 0.05, "wps": 1.2, "pitch_cv": 0.05, "secs": 3.0}
    assert estimate("hmm okay", feats=slow_flat, baseline={"rms": 0.06, "wps": 2.6, "pitch_cv": 0.18}).label == "tired"
    sr = 16000
    t = np.arange(sr * 2) / sr
    f = audio_features((0.2 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), 6)
    assert f["secs"] == pytest.approx(2.0) and f["rms"] > 0.1


def test_mood_hint_reaches_claude_and_can_be_turned_off(tmp_path):
    cl = Recorder()
    a, spk, mem, met, r = make(tmp_path, cl)
    a.handle(H("why is this still not working again?"))
    settle(a, spk); time.sleep(0.2)
    assert "weakly suggest" in cl.sent[-1]
    a.handle(H("stop analysing my mood"))
    a.handle(H("why is this still not working again?"))
    settle(a, spk); time.sleep(0.2)
    assert "weakly suggest" not in cl.sent[-1] and a.mood.label == "unclear"


# ------------------------------------------------------------------ metrics + outage honesty
def test_metrics_report_real_percentiles_and_none_when_empty():
    m = Metrics()
    assert m.summary()["stages"] == {} and m.summary()["within_target"] is None
    for v in (0.5, 0.7, 0.9, 1.1, 3.0):
        m.record("first_audio", v)
    s = m.summary()
    st = s["stages"]["first_audio"]
    assert st["n"] == 5 and st["p50"] == 0.9 and st["p99"] > 2.5 and s["within_target"] == 0.8
    m.record("stt", -1); m.record("stt", 9999)
    assert "stt" not in m.summary()["stages"]


def test_first_audio_latency_is_measured_from_a_real_turn(tmp_path):
    a, spk, mem, met, r = make(tmp_path, Recorder())
    h = H("what time is it"); h.latency_after_speech = 0.3
    a.handle(h)
    a._speaking_changed(True)
    s = met.summary()["stages"]
    assert 0.3 <= s["first_audio"]["last"] < 1.0 and s["stt"]["n"] == 1


def test_claude_outage_is_reported_retried_once_and_never_faked(tmp_path):
    cl = Down()
    a, spk, mem, met, r = make(tmp_path, cl)
    events = []
    a.bus = type("B", (), {"emit": lambda s, t, **d: events.append((t, d))})()
    a.handle(H("explain how dns works"))
    settle(a, spk); time.sleep(0.3)
    said = " ".join(t for _, t in spk.said)
    assert cl.calls == 2                                                                  # one safe retry, then stop
    assert "can't reach Claude" in said and "conversation is kept" in said
    assert ("brain", {"value": {"ok": False, "detail": "ConnectionError"}}) in events
    assert met.summary()["errors"], "the outage must be recorded"
    assert r.client is cl                                                                 # no silent swap to another model
    r.client = Recorder()                                                                 # Claude comes back
    a.handle(H("and the date?"))
    settle(a, spk); time.sleep(0.3)
    assert a._brain_ok is True and met.summary()["recoveries"]


# ------------------------------------------------------------------ name anywhere, Claude-routed actions, learned shortcuts
def test_name_addressed_at_the_end_or_set_off_wakes_but_mid_sentence_does_not():
    for t, key in (("So, Doom.", "doom"), ("How are you, Doom?", "doom"), ("Switch to Vicktor.", "vicktor"), ("Can you switch to Doom?", "doom"),
                   ("Vista, open safari", "vicktor")):
        assert match_persona(t) and match_persona(t)[2] == key, t
    assert match_persona("So, Doom.")[0] == ""                                    # filler is not a command
    for t in ("the doom of rome", "tell me about the Doom game now", "what time is it"):
        assert match_persona(t) is None, t


def test_in_standby_his_name_in_your_voice_wakes_him_and_switch_works():
    a, spk, mem, met, r = make(__import__("pathlib").Path(__import__("tempfile").mkdtemp()), Recorder(), strict_activation=True)
    a.active_until = 0.0
    a.handle(H("So, Doom."))
    assert a.persona_key == "doom" and a.active_until > 0
    a.go_silent()
    a.handle(H("Switch to Vicktor."))
    settle(a, spk)
    assert a.persona_key == "vicktor" and a.active_until > 0
    a.go_silent()
    a.handle(H("How are you, Doom?", None, "unknown"))                            # a clearly different voice still cannot call him
    assert a.active_until == 0.0


class Router(SlowClaude):
    def __init__(self, phrase): super().__init__(parts=(f"ACTION: {phrase}",)); self.calls = 0
    def stream(self, model, system, messages):
        self.calls += 1
        yield from super().stream(model, system, messages)


def test_claude_picks_an_allowlisted_action_and_the_shortcut_is_learned(tmp_path):
    from backend.intelligence.training import TrainingStore
    ran = []
    cl = Router("open safari")
    a, spk, mem, met, r = make(tmp_path, cl)
    r.training = TrainingStore(tmp_path / "t")
    a.automation._run = lambda *c, **k: (ran.append(c), type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})())[1]
    a.automation._apps = ["Safari", "Notes"]
    a.handle(H("could you bring up the web browser for me?"))
    settle(a, spk); time.sleep(0.5)
    assert any("Safari" in str(c) for c in ran), ran
    assert not any("ACTION" in t for _, t in spk.said)                            # the routing line is never spoken
    assert r.training.alias("could you bring up the web browser for me?") == "open safari"
    n = cl.calls
    a.handle(H("could you bring up the web browser for me?"))                       # second time: instant, no Claude
    time.sleep(0.3)
    assert cl.calls == n and len(ran) == 2


def test_claude_cannot_invent_or_escalate_actions(tmp_path):
    cl = Router("rm -rf ~")
    a, spk, mem, met, r = make(tmp_path, cl)
    a.handle(H("please wipe my home folder?"))
    settle(a, spk); time.sleep(0.4)
    assert a.pending is None and any("can't do it" in t for _, t in spk.said)
    cl2 = Router("close notes")                                                    # risky: still needs a spoken yes
    a2, spk2, *_ = make(tmp_path, cl2)
    a2.handle(H("shut that notes thing down?"))
    settle(a2, spk2); time.sleep(0.4)
    assert a2.pending is not None and a2.pending[0].kind == "quit_app"
