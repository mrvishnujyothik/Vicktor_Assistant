"""Any audio device: selection modes, speaker failover, text fallback, mic-less honesty, device tests, dashboard API."""
import json
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.events import EventBus
from backend.api.metrics import Metrics
from backend.api.server import create_app
from backend.intelligence.response_generator import Responder
from backend.voice.assistant import Assistant
from backend.voice.audio_manager import AudioManager, MODES
from backend.voice.listener import Listener
from backend.voice.text_to_speech import Speaker
from backend.voice.wake_word import match_persona
from tests.test_api import Ctl, TOKEN
from tests.test_audio import CFG, FakeSD, dev
from tests.test_responsiveness import H, SlowClaude

# a desk with everything: built-in, USB speakerphone, Bluetooth headset, wired USB mic, monitor speakers
DESK = [dev("Mac mini Speakers", 0, 2), dev("EMEET OfficeCore M1A", 1, 0), dev("EMEET OfficeCore M1A", 0, 2),
        dev("AirPods Pro", 1, 2), dev("USB Podcast Mic", 1, 0), dev("LG ULTRAFINE", 0, 2)]
TRX = lambda: {"Mac mini Speakers": "builtin", "EMEET OfficeCore M1A": "usb", "AirPods Pro": "bluetooth",
               "USB Podcast Mic": "usb", "LG ULTRAFINE": "display"}


class SD(FakeSD):
    """Fake PortAudio whose playback fails on chosen output devices, and whose device list can change."""
    def __init__(self, devices, default=(0, 0)):
        super().__init__(devices, default)
        self.broken, self.played, self.stops = set(), [], 0
    def play(self, y, device=None, **k):
        if device in self.broken:
            raise OSError("device vanished")
        self.played.append(device)
    def stop(self): self.stops += 1


def am_for(devs, default, **cfg):
    sd = SD(devs, default)
    return AudioManager(dict(CFG, **cfg), sd, transports=TRX), sd


def idx(devs, name, out=True):
    return next(i for i, d in enumerate(devs) if d["name"] == name and d["max_output_channels" if out else "max_input_channels"] > 0)


# ---------------------------------------------------------------- selection modes
def test_auto_follows_whatever_macos_uses_and_ignores_brand_lists():
    am, _ = am_for(DESK, (3, 3), audio_mode="auto", preferred_devices=["EMEET"])
    assert am.input_device().name == "AirPods Pro" and am.output_device().name == "AirPods Pro"      # existing config wins, no brand favoured
    am, _ = am_for(DESK, (4, 0), audio_mode="auto")
    assert am.input_device().name == "USB Podcast Mic" and am.output_device().name == "Mac mini Speakers"   # separate devices are fine


def test_auto_falls_back_to_the_best_other_device_when_the_default_disappears():
    gone = [d for d in DESK if d["name"] != "AirPods Pro"]
    am, _ = am_for(gone, (3, 3), audio_mode="auto")                                                   # default index now points at something else
    assert am.output_device() is not None and am.output_device().name != "AirPods Pro"
    assert am.input_device() is not None


def test_preferred_mode_uses_your_list_then_falls_back():
    am, _ = am_for(DESK, (0, 0), audio_mode="preferred", preferred_devices=["airpods", "lg"])
    assert am.output_device().name == "AirPods Pro" and am.input_device().name == "AirPods Pro"
    am, _ = am_for([d for d in DESK if d["name"] != "AirPods Pro"], (0, 0), audio_mode="preferred", preferred_devices=["airpods", "lg"])
    assert am.output_device().name == "LG ULTRAFINE"                                                  # first preference missing: next one
    assert am.input_device() is not None                                                              # nothing preferred has a mic: still listens


def test_manual_mode_is_exact_and_never_substituted():
    am, _ = am_for(DESK, (0, 0), audio_mode="manual", input_device="USB Podcast Mic", output_device="LG ULTRAFINE")
    assert (am.input_device().name, am.output_device().name) == ("USB Podcast Mic", "LG ULTRAFINE")
    am, _ = am_for([d for d in DESK if d["name"] != "LG ULTRAFINE"], (0, 0), audio_mode="manual", output_device="LG ULTRAFINE")
    assert am.output_device() is None and am.output_candidates() == []                                # missing: reported, not swapped


def test_set_selection_changes_live_persists_and_wakes_the_listener(tmp_path):
    sd = SD(DESK, (0, 0))
    am = AudioManager(dict(CFG, audio_mode="auto"), sd, transports=TRX, prefs_path=tmp_path / "prefs.json")
    woke = []
    am.on_selection(lambda: woke.append(1))
    am.set_selection("manual", "USB Podcast Mic", "LG ULTRAFINE")
    assert woke and am.input_device().name == "USB Podcast Mic" and am.output_device().name == "LG ULTRAFINE"
    saved = json.loads((tmp_path / "prefs.json").read_text())
    assert saved["audio_mode"] == "manual" and oct((tmp_path / "prefs.json").stat().st_mode & 0o777) == "0o600"
    again = AudioManager(dict(CFG), SD(DESK, (0, 0)), transports=TRX, prefs_path=tmp_path / "prefs.json")   # next start remembers it
    assert again.mode == "manual" and again.output_device().name == "LG ULTRAFINE"
    with pytest.raises(ValueError):
        am.set_selection("whatever")
    assert set(MODES) == {"auto", "preferred", "manual"}


def test_a_recently_failed_device_goes_last_but_is_still_a_last_resort():
    am, _ = am_for(DESK, (3, 3), audio_mode="auto")
    first = am.output_candidates()[0]
    am.mark_bad("output", first)
    c = am.output_candidates()
    assert c[0].name != first.name and c[-1].name == first.name


def test_no_brand_is_hardcoded_in_the_shipped_config():
    from backend.voice.audio_manager import load_config
    cfg = load_config()
    assert not cfg.get("preferred_devices") and cfg.get("audio_mode") == "auto"


# ---------------------------------------------------------------- speaker failover
def speaker(am):
    return Speaker(am, synth_fn=lambda t, v, r, sr, **k: np.zeros(int(sr * 0.05), np.float32))


def test_speaker_unplugged_while_speaking_replays_on_another_speaker_and_says_so():
    am, sd = am_for(DESK, (3, 3), audio_mode="auto")                      # AirPods (index 3) are the active speaker
    sp = speaker(am)
    sp.say_stream(iter(["First sentence."]), block=True)
    assert sd.played == [3]
    sd.broken.add(3)                                                       # headset drops mid-conversation
    sp.say_stream(iter(["Second sentence.", "Third sentence."]), block=True)
    assert sd.played[1:] and 3 not in sd.played[1:] and len(sd.played) == 3   # nothing lost: both sentences heard elsewhere
    kinds = [e["kind"] for e in am.events]
    assert "fallback" in kinds and any(e.get("failed") == "AirPods Pro" for e in am.events)
    assert am.events[-1]["kind"] == "output_active" or "output_active" in kinds


def test_when_no_speaker_works_the_words_still_arrive_as_text():
    am, sd = am_for([d for d in DESK if d["max_output_channels"] == 0], (0, 0), audio_mode="auto")   # microphones only
    sp = speaker(am)
    got = []
    sp.on_unspoken = got.append
    sp.say_stream(iter(["Nobody can hear this aloud."]), block=True)
    assert got == ["Nobody can hear this aloud."] and "output_unavailable" in [e["kind"] for e in am.events]
    am, sd = am_for(DESK, (0, 0), audio_mode="auto")
    sd.broken.update(range(len(DESK)))                                     # every output fails
    sp = speaker(am); got.clear(); sp.on_unspoken = got.append
    sp.say_stream(iter(["Everything is broken."]), block=True)
    assert got == ["Everything is broken."] and "output_failed" in [e["kind"] for e in am.events]


def test_an_interrupt_during_failover_is_not_reported_as_a_failure():
    am, sd = am_for(DESK, (3, 3), audio_mode="auto")
    sp = speaker(am); got = []
    sp.on_unspoken = got.append
    sd.broken.add(3)
    sp.say_stream(iter(["Long sentence."] * 30)); time.sleep(0.05); sp.stop()
    assert got == [] and not sp.is_speaking


# ---------------------------------------------------------------- microphone honesty
def test_without_a_microphone_it_says_so_instead_of_pretending_to_listen():
    am, sd = am_for([d for d in DESK if d["max_input_channels"] == 0], (0, 0), audio_mode="auto")
    ls = Listener(am, stt=None, vad=type("V", (), {"__call__": lambda *a: 0.0})(), on_heard=lambda h: None, match=match_persona) \
        if False else Listener.__new__(Listener)
    ls.am, ls._stop = am, False
    t = threading.Thread(target=ls.run, daemon=True)
    t.start(); time.sleep(0.3)
    ls._stop = True
    am.set_selection("auto")                                                # wakes the wait so the thread can end
    t.join(3)
    assert "input_unavailable" in [e["kind"] for e in am.events]            # said out loud, not silently "listening"
    assert am.input_device() is None and not t.is_alive()


# ---------------------------------------------------------------- the assistant never leaves you without feedback
def asst(devs, default, **cfg):
    am, sd = am_for(devs, default, merge_window_s=0.25, incomplete_wait_s=0.3, filler_delay_s=0.2, barge_confirm_s=0.0, strict_activation=False, **cfg)
    sp = speaker(am)
    r = Responder(client=SlowClaude(), persona="vicktor", address_as="Master Vishnu")
    bus, met, notes = EventBus(), Metrics(), []
    a = Assistant(am, None, None, sp, r, match_persona, log=lambda *x: None, bus=bus, metrics=met)
    a.notify_fn = lambda title, text: notes.append((title, text))
    a.active_until = a.clock() + 1e6
    return a, sd, am, bus, met, notes


def test_no_speaker_means_dashboard_text_plus_a_desktop_notification():
    a, sd, am, bus, met, notes = asst([d for d in DESK if d["max_output_channels"] == 0], (0, 0))
    a.handle(H("what time is it"))
    time.sleep(1.4)
    texts = [e["text"] for e in bus.history if e["type"] == "reply"]
    assert texts and "It's" in texts[0]                                    # visible answer
    assert notes and "no speaker" in notes[0][0].lower() and "It's" in notes[0][1]
    assert any(e["kind"] == "text_fallback" for e in am.events) and met.summary()["errors"]


def test_notifications_are_rate_limited_and_sanitised(monkeypatch):
    a, sd, am, bus, met, notes = asst([d for d in DESK if d["max_output_channels"] == 0], (0, 0))
    for _ in range(5):
        a._unspoken("something")
    time.sleep(1.2)
    a._unspoken("again"); time.sleep(1.2)
    assert len(notes) == 1 and notes[0][1].count("something") == 5
    import backend.voice.assistant as mod
    seen = []
    monkeypatch.setattr(mod.subprocess, "run", lambda cmd, **k: seen.append(cmd))
    Assistant._desktop_notify('Ti"tle', 'say "hi" \\ do shell script "rm -rf ~"\n')
    script = seen[0][2]
    assert seen[0][:2] == ["osascript", "-e"] and script.count('"') == 4 and "\\" not in script and "\n" not in script


def test_audio_events_reach_the_dashboard_and_the_history_panel():
    a, sd, am, bus, met, notes = asst(DESK, (3, 3))
    am.emit("fallback", side="output", failed="AirPods Pro", to="Mac mini Speakers")
    am.emit("device_disconnected", name="AirPods Pro")
    time.sleep(0.4)
    assert bus.state["audio"] and bus.state["audio"]["output"]
    assert met.summary()["recoveries"] and "fallback" in met.summary()["recoveries"][-1]["what"]


def test_switching_between_vicktor_and_doom_never_touches_the_audio_selection():
    a, sd, am, bus, met, notes = asst(DESK, (3, 3))
    before = (am.input_device().name, am.output_device().name, dict(am.config))
    a.handle(H("switch to Doom")); a.handle(H("what time is it")); a.handle(H("switch to Vicktor"))
    time.sleep(0.3)
    assert (am.input_device().name, am.output_device().name, dict(am.config)) == before and a.persona_key == "vicktor"


# ---------------------------------------------------------------- real checks and the dashboard API
def test_device_tests_report_capture_and_playback_per_device():
    am, sd = am_for(DESK, (0, 0), audio_mode="auto")
    r = am.test_input(am.list_devices()[4])
    assert r["ok"] and r["device"] == "USB Podcast Mic" and r["level_dbfs"] < 0
    assert am.test_output(am.list_devices()[5]) == {"ok": True, "device": "LG ULTRAFINE"}
    sd.broken.add(5)
    bad = am.test_output(am.list_devices()[5])
    assert bad["ok"] is False and bad["error"] == "OSError"                # a failing speaker is reported, not hidden


@pytest.fixture
def api(tmp_path):
    am, sd = am_for(DESK, (3, 3), audio_mode="auto")
    am.prefs_path = tmp_path / "p.json"
    ctl = Ctl()
    ctl.mic_muted = False
    return TestClient(create_app(EventBus(), ctl, TOKEN, dist=tmp_path, audio=am)), am, ctl


H_ = {"X-Vicktor-Token": TOKEN}


def test_audio_api_needs_the_token(api):
    c, am, ctl = api
    for method, path, body in (("get", "/api/audio", None), ("post", "/api/audio/select", {"mode": "auto"}),
                               ("post", "/api/audio/test", {"kind": "output"})):
        r = getattr(c, method)(path, **({} if body is None else {"json": body}))
        assert r.status_code == 401, path
    assert am.mode == "auto"


def test_audio_api_lists_selects_and_tests_real_devices_only(api):
    c, am, ctl = api
    st = c.get("/api/audio", headers=H_).json()
    assert st["mode"] == "auto" and st["output"] == "AirPods Pro" and {d["name"] for d in st["devices"]} >= {"LG ULTRAFINE", "USB Podcast Mic"}
    r = c.post("/api/audio/select", headers=H_, json={"mode": "manual", "input": "USB Podcast Mic", "output": "LG ULTRAFINE"})
    assert r.status_code == 200 and r.json()["output"] == "LG ULTRAFINE" and r.json()["input"] == "USB Podcast Mic"
    assert c.post("/api/audio/select", headers=H_, json={"mode": "manual", "output": "Not A Device"}).status_code == 422
    assert c.post("/api/audio/select", headers=H_, json={"mode": "bogus"}).status_code == 422
    assert c.post("/api/audio/test", headers=H_, json={"kind": "output"}).json() == {"ok": True, "device": "LG ULTRAFINE"}
    assert c.post("/api/audio/test", headers=H_, json={"kind": "input"}).json()["ok"] is True
    assert c.post("/api/audio/test", headers=H_, json={"kind": "input", "device": "Nope"}).status_code == 422
    assert c.post("/api/audio/test", headers=H_, json={"kind": "shell"}).status_code == 422
    ctl.mic_muted = True                                                    # microphone privacy: no capture while muted
    assert c.post("/api/audio/test", headers=H_, json={"kind": "input"}).json()["error"] == "microphone is muted"
