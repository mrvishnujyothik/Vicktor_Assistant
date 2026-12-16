import shutil

import numpy as np
import pytest

from backend.intelligence.personas import DOOM, PERSONAS, VICKTOR
from backend.intelligence.response_generator import Responder
from backend.voice.assistant import Assistant
from backend.voice.audio_manager import AudioManager
from backend.voice.listener import Heard
from backend.voice.wake_word import match_persona
from tests.test_audio import CFG, EMEET, FakeSD, TR
from tests.test_phase3 import FakeClaude, NOW


@pytest.mark.parametrize("text,key,cmd", [
    ("Vicktor, what time is it", "vicktor", "what time is it"),
    ("Doom, analyse this project", "doom", "analyse this project"),
    ("Hey Doom explain DNS", "doom", "explain dns"),
    ("Doctor Doom what is my schedule", "doom", "what is my schedule"),
    ("Dr. Doom switch to vicktor", "doom", "switch to vicktor"),
    ("Victor open Claude", "vicktor", "open claude"),
])
def test_match_persona_positive(text, key, cmd):
    m = match_persona(text)
    assert m is not None and m[2] == key and m[0] == cmd


@pytest.mark.parametrize("text", ["", "room temperature please", "the doom of rome", "what time is it"])
def test_match_persona_negative(text):
    assert match_persona(text) is None


def test_doom_is_enhanced_brain_and_vicktor_is_not():
    assert DOOM.model == "claude-opus-5-5" and DOOM.max_tokens > VICKTOR.max_tokens
    c = FakeClaude()
    r = Responder(client=c, now=NOW, persona="vicktor", persona_models=None)
    r.reply("why is the sky blue")
    r.set_persona("doom")
    r.reply("and at sunset")
    assert c.calls[0]["model"] == "claude-haiku-5-5" and c.calls[0]["max_tokens"] == 300
    assert c.calls[1]["model"] == "claude-opus-5-5" and c.calls[1]["max_tokens"] == 700
    assert "Doom" in c.calls[1]["system"] and "Doom" not in c.calls[0]["system"]
    assert c.calls[1]["messages"][0]["content"] == "why is the sky blue"  # context survives the switch


def test_model_override_and_address_as():
    c = FakeClaude()
    r = Responder(client=c, now=NOW, persona="doom", persona_models={"doom": "claude-sonnet-5-5"}, address_as="sir")
    r.reply("explain relativity")
    assert c.calls[0]["model"] == "claude-sonnet-5-5" and "sir" in c.calls[0]["system"]


def test_persona_phrases_complete():
    keys = set(VICKTOR.phrases)
    assert keys == set(DOOM.phrases) and {"time", "date", "ready", "sleep", "nokey"} <= keys
    assert Responder(client=None, now=NOW, persona="vicktor").local("what time is it") == "Certainly. It's 3:05 PM."


class Spk:
    is_speaking = False

    def __init__(self): self.said, self.persona = [], None
    def say(self, t, block=False): self.said.append((self.persona.key if self.persona else None, t))
    def say_stream(self, it, block=False):
        for x in it: self.said.append((self.persona.key if self.persona else None, x))
    def stop(self): pass
    def set_persona(self, p): self.persona = p


def asst():
    am = AudioManager(dict(CFG, follow_up_window_s=8), FakeSD(EMEET), transports=TR)
    spk = Spk()
    r = Responder(client=None, now=NOW, persona="vicktor")
    a = Assistant(am, None, None, spk, r, match_persona, clock=lambda: 0.0, log=lambda *x: None)
    spk.set_persona(PERSONAS["vicktor"])
    return a, spk


def H(text):
    m = match_persona(text)
    return Heard(text, m is not None, m[0] if m else "", m[1] if m else 0.0, 0.1, 0.1, persona=m[2] if m else None)


def test_wake_name_selects_voice_and_wording():
    a, spk = asst()
    a.handle(H("Vicktor what time is it"))
    a.handle(H("Doom what time is it"))
    a.handle(H("Vicktor what time is it"))
    assert spk.said == [("vicktor", "Certainly. It's 3:05 PM."),
                        ("doom", "Doom permits you to know the hour. It is 3:05 PM."),
                        ("vicktor", "Certainly. It's 3:05 PM.")]


def test_followup_stays_in_current_persona_and_switch_command():
    a, spk = asst()
    a.handle(H("Doom hello"))
    a.handle(H("what is the date"))                 # follow-up, no wake word -> still Doom
    assert [k for k, _ in spk.said] == ["doom", "doom"]
    a.handle(H("Doom switch to vicktor"))
    assert spk.said[-1] == ("vicktor", "Vicktor online. All systems nominal.")
    a.handle(H("Vicktor switch to Doom mode"))
    assert spk.said[-1] == ("doom", "Doom is ready.")


def f0(y, sr):
    y = y[: int(sr * 1.2)] - np.mean(y[: int(sr * 1.2)])
    ac = np.correlate(y, y, "full")[len(y) - 1:]
    lo, hi = int(sr / 400), int(sr / 60)
    return sr / (lo + int(np.argmax(ac[lo:hi])))


@pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS say")
def test_real_voices_are_distinct_and_doom_is_deeper():
    from backend.voice.text_to_speech import Speaker, _default_synth
    sr = 22050
    am = AudioManager(dict(CFG, accent=False), FakeSD(EMEET), transports=TR)  # clear voices: compare depth
    sp = Speaker(am)
    out = {}
    for key in ("vicktor", "doom"):
        sp.set_persona(PERSONAS[key])
        voice, rate = sp._voice()
        out[key] = sp.synth("Good evening. All systems are running smoothly and ready for your command.",
                            voice, rate, sr, **sp._fx())
        assert len(out[key]) > sr and np.abs(out[key]).max() > 0.3 and np.abs(out[key]).max() <= 0.91
    print("F0 vicktor %.0f Hz  doom %.0f Hz" % (f0(out["vicktor"], sr), f0(out["doom"], sr)))
    assert f0(out["doom"], sr) < 0.9 * f0(out["vicktor"], sr)
    assert not np.allclose(out["vicktor"][:sr], out["doom"][:sr])


def test_clarity_dsp_building_blocks():
    from backend.voice.voice_effects import compress, doom, jarvis, lowpass, presence
    sr = 44100
    t = np.arange(sr) / sr
    hi = np.sin(2 * np.pi * 3000 * t).astype(np.float32) * 0.2
    lo = np.sin(2 * np.pi * 200 * t).astype(np.float32) * 0.2
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    assert rms(lowpass(hi, sr, 500)) < 0.05 * rms(hi) and rms(lowpass(lo, sr, 500)) > 0.9 * rms(lo)
    assert rms(presence(hi, sr)) > 1.3 * rms(hi)            # consonant band is lifted
    assert abs(rms(presence(lo, sr)) - rms(lo)) < 0.05 * rms(lo)   # low band untouched
    loud, quiet = np.full(2000, 0.8, np.float32), np.full(2000, 0.1, np.float32)
    c = compress(np.concatenate([loud, quiet]), sr)
    assert (np.abs(c[:2000]).max() / np.abs(c[2000:]).max()) < 0.8 / 0.1   # range squeezed
    for fx in (doom, jarvis):
        y = fx(lo + hi, sr)
        assert np.abs(y).max() <= 0.91 and np.isfinite(y).all()
        assert len(y) < len(lo) * 1.35                       # no stretching / long smearing reverb tail


def test_accent_voice_selection(monkeypatch):
    import backend.voice.text_to_speech as tts
    from backend.voice.text_to_speech import Speaker
    mk = lambda **c: Speaker(AudioManager(dict(CFG, **c), FakeSD(EMEET), transports=TR))
    monkeypatch.setattr("backend.voice.voice_tuning.load_tuning", lambda key, path=None: {})
    sp = mk(accent=True); sp.set_persona(DOOM)
    monkeypatch.setattr(tts, "_VOICES", {"Daniel", "Milena"})
    assert sp._pick() == ("Milena", 150, 30, 0.92)                  # only the female Russian voice installed
    monkeypatch.setattr(tts, "_VOICES", {"Daniel", "Milena", "Yuri"})
    assert sp._pick()[0] == "Yuri" and sp._fx()["pbas"] == 40       # male Russian voice preferred
    monkeypatch.setattr(tts, "_VOICES", {"Daniel"})
    monkeypatch.setattr(tts, "piper_available", lambda n: True)
    assert sp._pick()[0] == "piper:en_GB-alan-medium"               # none installed -> natural neural voice
    monkeypatch.setattr(tts, "piper_available", lambda n: False)
    assert sp._pick()[:3] == ("Daniel", 150, 40)                    # no model either -> system voice fallback
    monkeypatch.setattr(tts, "_VOICES", {"Daniel", "Yuri"})
    monkeypatch.setattr(tts, "piper_available", lambda n: True)
    off = mk(accent=False); off.set_persona(DOOM)
    assert off._pick()[0] == "piper:en_GB-alan-medium"              # accent switched off -> neural voice
    v = mk(); v.set_persona(VICKTOR)
    assert v._pick()[0] == "piper:en_GB-alan-medium"                # Vicktor: natural neural voice, never the accent
    monkeypatch.setattr(tts, "piper_available", lambda n: False)
    assert v._pick()[0] == "Daniel"                                 # model missing -> system voice fallback


def test_installed_voices_parses_both_listing_formats(monkeypatch):
    import subprocess
    import backend.voice.text_to_speech as tts
    out = ("Daniel (English (UK))   en_GB    # Hello! My name is Daniel.\n"
           "Milena                 ru_RU    # Здравствуйте!\n"
           "Bad News               en_US    # Hello!\n")
    monkeypatch.setattr(tts, "_VOICES", None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: type("R", (), {"stdout": out})())
    v = tts.installed_voices()
    assert {"Daniel", "Daniel (English (UK))", "Milena", "Bad News"} <= v


def test_doom_natural_has_none_of_the_robotic_ingredients():
    from backend.voice.voice_effects import EFFECTS, doom_natural
    assert DOOM.effect == "doom_natural" and "doom_natural" in EFFECTS
    sr = 44100
    t = np.arange(sr) / sr
    x = (0.3 * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    y = doom_natural(x, sr, mask=0.45)            # the metallic-resonance knob must have no effect here
    assert np.allclose(y, doom_natural(x, sr))
    spec = np.abs(np.fft.rfft(y[: sr]))
    assert spec[1000:].max() < 0.05 * spec.max()   # no added buzzy high-frequency junk


def test_prompts_do_not_deny_control_capability():
    for p in (VICKTOR, DOOM):
        s = p.system.lower()
        assert "cannot yet operate" not in s and "can operate the user's mac" in s
