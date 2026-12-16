import numpy as np
import pytest

from backend.intelligence.personas import DOOM
from backend.voice import voice_tuning as vt
from backend.voice.audio_manager import AudioManager
from backend.voice.text_to_speech import Speaker
from backend.voice.voice_effects import doom
from tests.test_audio import CFG, EMEET, FakeSD, TR


def test_commands_move_in_the_right_direction_and_clamp():
    t = vt.apply_command({}, "deeper")
    assert t["pitch_mult"] < 1.0
    for _ in range(30):
        t = vt.apply_command(t, "deeper")
    assert t["pitch_mult"] == vt.LIMITS["pitch_mult"][0]            # cannot be pushed into unintelligibility
    t = vt.apply_command({}, "slower", {"rate": 158})
    assert t["rate"] == 146
    assert vt.apply_command({}, "faster", {"rate": 158})["rate"] == 170
    assert vt.apply_command({}, "metal+")["mask"] > vt.DEFAULTS["mask"]
    assert vt.apply_command({}, "reverb-")["reverb"] < vt.DEFAULTS["reverb"]
    with pytest.raises(ValueError):
        vt.apply_command({}, "louder")


def test_save_load_reset_roundtrip(tmp_path):
    f = tmp_path / "t.yaml"
    vt.save_tuning("doom", {"rate": 140, "sub": 0.3}, f)
    assert vt.load_tuning("doom", f) == {"rate": 140, "sub": 0.3}
    vt.save_tuning("doom", {}, f)
    assert vt.load_tuning("doom", f) == {}


def test_speaker_honours_saved_tuning(monkeypatch):
    sp = Speaker(AudioManager(dict(CFG, accent=False), FakeSD(EMEET), transports=TR))
    sp.set_persona(DOOM)
    monkeypatch.setattr(vt, "load_tuning", lambda key, path=None: {})
    monkeypatch.setattr("backend.voice.voice_tuning.load_tuning", lambda key, path=None: {})
    base = sp._pick()
    tuned = {"rate": 140, "pitch_mult": 0.9, "sub": 0.4, "reverb": 2.0}
    monkeypatch.setattr("backend.voice.voice_tuning.load_tuning", lambda key, path=None: tuned)
    v, rate, pbas, pitch = sp._pick()
    assert rate == 140 and abs(pitch - base[3] * 0.9) < 1e-9
    assert sp._fx()["params"] == {"sub": 0.4, "reverb": 2.0}


def test_effect_parameters_change_the_sound():
    sr = 44100
    t = np.arange(sr) / sr
    x = (0.3 * np.sin(2 * np.pi * 150 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
    base, big_verb = doom(x, sr), doom(x, sr, reverb=3.0)
    assert len(big_verb) > len(base)                                 # longer tail
    assert not np.allclose(doom(x, sr, mask=0.4)[:sr // 2], base[:sr // 2])
    assert not np.allclose(doom(x, sr, sub=0.6)[:sr // 2], base[:sr // 2])
    for y in (base, big_verb, doom(x, sr, sub=0.6, mask=0.45, reverb=3.0)):
        assert np.isfinite(y).all() and np.abs(y).max() <= 0.91


def test_presets_stay_within_limits():
    for name, tun in vt.PRESETS.items():
        for k, v in tun.items():
            lo, hi = vt.LIMITS[k]
            assert lo <= v <= hi, (name, k, v)
