import datetime as dt
import shutil
import time

import numpy as np
import pytest

from backend.intelligence.response_generator import Responder
from backend.voice.assistant import Assistant
from backend.voice.listener import Heard
from backend.voice.text_to_speech import Speaker, split_sentences, synth
from backend.voice.wake_word import match_persona, match_wake_word
from tests.test_audio import CFG, EMEET, FakeSD, TR
from backend.voice.audio_manager import AudioManager

NOW = lambda: dt.datetime(2026, 12, 16, 15, 5)


class SDPlay(FakeSD):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.played, self.stopped = [], 0

    def play(self, y, **k): self.played.append(len(y))
    def stop(self): self.stopped += 1


class FakeClaude:
    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        b = type("B", (), {"type": "text", "text": "Because of Rayleigh scattering."})()
        return type("M", (), {"content": [b]})()


def test_local_answers():
    r = Responder(client=None, now=NOW)
    assert r.local("what time is it") == "It's 3:05 PM."
    assert "Wednesday, December 16" in r.local("what's the date today")
    assert r.local("hello there").startswith("Hello")
    assert r.local("explain quantum physics") is None


def test_claude_fallback_keeps_context():
    c = FakeClaude()
    r = Responder(client=c, now=NOW)
    r.reply("why is the sky blue")
    r.reply("and at sunset")
    assert len(c.calls) == 2
    assert c.calls[1]["messages"][0]["content"] == "why is the sky blue"  # follow-up sees history
    assert c.calls[1]["messages"][-1]["content"] == "and at sunset"


def test_no_key_is_graceful():
    assert "API key" in Responder(client=None).reply("explain relativity")


def test_split_sentences():
    assert split_sentences("Hi there. How are you? Fine!") == ["Hi there.", "How are you?", "Fine!"]


def test_speaker_plays_each_sentence_and_stops():
    sd = SDPlay(EMEET, default=(1, 2))
    am = AudioManager(CFG, sd, transports=TR)
    sp = Speaker(am, synth_fn=lambda t, v, r, sr: np.zeros(int(sr * 0.05), np.float32))
    sp.say("One. Two. Three.", block=True)
    assert len(sd.played) == 3 and not sp.is_speaking
    sp2 = Speaker(am, synth_fn=lambda t, v, r, sr: np.zeros(sr * 5, np.float32))
    sp2.say("Long sentence.")
    time.sleep(0.2)
    assert sp2.is_speaking
    t0 = time.time()
    sp2.stop()
    assert time.time() - t0 < 0.5 and not sp2.is_speaking


class Spk:
    is_speaking = False
    def __init__(self): self.said, self.stopped = [], 0
    def say(self, t, block=False): self.said.append(t)
    def say_stream(self, it, block=False):
        for x in it: self.said.append(x)
    def stop(self): self.stopped += 1


def make_asst(clock):
    am = AudioManager(dict(CFG, follow_up_window_s=8, continuous=False), FakeSD(EMEET), transports=TR)
    spk = Spk()
    a = Assistant(am, None, None, spk, Responder(client=None, now=NOW), match_wake_word,
                  clock=clock, log=lambda *x: None)
    return a, spk


def H(text, woke=False, cmd=""):
    return Heard(text, woke, cmd, 1.0, 0.1, 0.1)


def test_wake_then_followup_without_wake_word_then_expiry():
    t = [100.0]
    a, spk = make_asst(lambda: t[0])
    a.handle(H("Vicktor what time is it", True, "what time is it"))
    assert spk.said == ["It's 3:05 PM."]
    t[0] += 3
    a.handle(H("what's the date", False))          # follow-up inside window
    assert len(spk.said) == 2
    t[0] += 20
    a.handle(H("what time is it", False))          # window expired, no wake word
    assert len(spk.said) == 2


def test_stop_command_interrupts_and_ends_conversation():
    t = [0.0]
    a, spk = make_asst(lambda: t[0])
    a.handle(H("Vicktor hello", True, "hello"))
    a.handle(H("Vicktor stop", True, "stop"))
    assert spk.stopped == 1 and a.active_until == 0.0


def test_muted_while_speaking_and_barge_in():
    t = [0.0]
    a, spk = make_asst(lambda: t[0])
    spk.is_speaking = True
    assert a._muted() is True
    a._speech_started()
    assert spk.stopped == 0                         # barge-in off
    a.barge_in = True
    a.barge_confirm_s = 0.0
    assert a._muted() is False
    a._speech_started()
    assert spk.stopped == 1


@pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS say")
def test_real_synth_produces_audio():
    y = synth("Hello from Vicktor.")
    assert y.dtype == np.float32 and len(y) > 22050 * 0.5 and np.abs(y).max() > 0.05


def test_doom_persona_replies():
    r = Responder(client=None, now=NOW, persona="doom")
    assert r.local("what time is it") == "Doom permits you to know the hour. It is 3:05 PM."
    assert "Doom" in r.reply("explain relativity")  # no key -> in-character fallback
    assert r.phrase("ready", "x") == "Doom is ready."
    assert Responder(client=None, now=NOW).phrase("ready", "x") == "x"


def test_doom_effect_deepens_and_stays_bounded():
    from backend.voice.voice_effects import doom, resample
    sr = 22050
    t = np.arange(sr) / sr
    x = (0.4 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    assert len(resample(x, 1.25)) == int(len(x) * 1.25)
    y = doom(x, sr)
    assert y.dtype == np.float32 and np.abs(y).max() <= 0.91 and len(y) > len(x)
    f = lambda a: np.abs(np.fft.rfft(a[:sr]))[:1000].argmax()
    assert f(resample(x, 1.25)) < f(x)  # pitch down
