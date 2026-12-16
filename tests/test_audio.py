import numpy as np
import pytest

from backend.voice.audio_manager import AudioManager
from backend.voice.diagnostics import dbfs, make_tone, run_diagnostics

CFG = {"preferred_devices": [], "follow_system_default": True, "input_device": None,
       "output_device": None, "sample_rate": 16000, "channels_in": 1, "strict_activation": False}
TR = lambda: {"EMEET OfficeCore M1A": "usb", "Mac mini Speakers": "builtin", "AirPods Pro": "bluetooth", "LG ULTRAFINE": "display"}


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


def mgr(cfg, devs, default=(0, 0)):
    return AudioManager(cfg, FakeSD(devs, default), transports=TR)


BT = [dev("Mac mini Speakers", 0, 2), dev("MacBook Mic", 1, 0), dev("AirPods Pro", 1, 2), dev("LG ULTRAFINE", 0, 2)]


def test_follows_system_default():
    am = mgr(CFG, BT, default=(2, 2))
    assert am.input_device().name == "AirPods Pro" and am.input_device().transport == "bluetooth"
    assert am.output_device().name == "AirPods Pro"


def test_preferred_list_beats_default_in_order():
    am = mgr(dict(CFG, preferred_devices=["nonexistent", "lg ultra"]), BT, default=(2, 2))
    assert am.output_device().name == "LG ULTRAFINE" and am.output_device().transport == "display"
    assert am.input_device().name == "AirPods Pro"  # LG has no mic -> falls through to default


def test_independent_input_output_and_index_selection():
    am = mgr(dict(CFG, input_device="MacBook Mic", output_device=3), BT, default=(2, 2))
    assert am.input_device().name == "MacBook Mic"
    assert am.output_device().name == "LG ULTRAFINE"


def test_explicit_device_missing_is_not_substituted():
    assert mgr(dict(CFG, input_device="Nope"), BT).input_device() is None


def test_auto_keyword_means_default():
    am = mgr(dict(CFG, input_device="auto"), BT, default=(1, 0))
    assert am.input_device().name == "MacBook Mic"


def test_bluetooth_disconnect_falls_back_to_builtin():
    am = mgr(CFG, [BT[0], BT[1]], default=(1, 0))
    assert am.input_device().name == "MacBook Mic"
    assert am.output_device().name == "Mac mini Speakers"


def test_no_devices():
    am = mgr(CFG, [])
    assert am.input_device() is None and am.output_device() is None


def test_diagnostics_pass_and_fail():
    assert run_diagnostics(mgr(CFG, EMEET, default=(1, 2))).passed
    rep = run_diagnostics(mgr(CFG, []))
    assert not rep.passed


def test_dsp_helpers():
    t = make_tone(440, 0.5, 16000, 0.2)
    assert t.shape[0] == 8000 and abs(t).max() <= 0.2 + 1e-6
    assert dbfs(np.zeros(100)) == -120.0
    assert -20 < dbfs(t) < -10
