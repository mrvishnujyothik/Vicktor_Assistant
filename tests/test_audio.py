import numpy as np
import pytest

from backend.voice.audio_manager import AudioManager
from backend.voice.diagnostics import dbfs, make_tone, run_diagnostics

CFG = {"preferred_device_name": "EMEET OfficeCore M1A", "input_device": None,
       "output_device": None, "sample_rate": 16000, "channels_in": 1}


class FakeSD:
    def __init__(self, devices, default=(0, 0)):
        self.devices = devices
        self.default = type("D", (), {"device": default})()

    def query_devices(self):
        return self.devices

    def check_input_settings(self, **k): pass
    def check_output_settings(self, **k): pass
    def rec(self, n, **k): return np.random.uniform(-0.1, 0.1, (n, 1)).astype("float32")
    def playrec(self, y, **k): return np.asarray(y).reshape(-1, 1)
    def play(self, *a, **k): pass
    def wait(self): pass


def dev(name, i, o):
    return {"name": name, "max_input_channels": i, "max_output_channels": o, "default_samplerate": 48000.0}


EMEET = [dev("Mac mini Speakers", 0, 2), dev("EMEET OfficeCore M1A", 1, 0), dev("EMEET OfficeCore M1A", 0, 2)]


def test_prefers_emeet_for_both_directions():
    am = AudioManager(CFG, FakeSD(EMEET, default=(1, 0)))
    assert am.input_device().index == 1
    assert am.output_device().index == 2  # EMEET even though system default is Mac speakers
    assert am.emeet_present()


def test_falls_back_when_emeet_disconnected():
    am = AudioManager(CFG, FakeSD([dev("Mac mini Speakers", 0, 2), dev("MacBook Mic", 1, 0)], default=(1, 0)))
    assert not am.emeet_present()
    assert am.output_device().name == "Mac mini Speakers"
    assert am.input_device().name == "MacBook Mic"


def test_explicit_device_missing_is_not_substituted():
    cfg = dict(CFG, input_device="Nope")
    am = AudioManager(cfg, FakeSD(EMEET))
    assert am.input_device() is None


def test_independent_selection():
    cfg = dict(CFG, output_device="Mac mini Speakers")
    am = AudioManager(cfg, FakeSD(EMEET))
    assert am.input_device().name.startswith("EMEET")
    assert am.output_device().name == "Mac mini Speakers"


def test_diagnostics_pass_and_fail():
    assert run_diagnostics(AudioManager(CFG, FakeSD(EMEET))).passed
    rep = run_diagnostics(AudioManager(CFG, FakeSD([dev("Other", 1, 2)])))
    assert not rep.passed


def test_dsp_helpers():
    t = make_tone(440, 0.5, 16000, 0.2)
    assert t.shape[0] == 8000 and abs(t).max() <= 0.2 + 1e-6
    assert dbfs(np.zeros(100)) == -120.0
    assert -20 < dbfs(t) < -10
