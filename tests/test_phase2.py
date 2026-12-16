import shutil
import subprocess
import tempfile
import wave

import numpy as np
import pytest

from backend.voice.vad import FRAME, Segmenter
from backend.voice.wake_word import match_wake_word


def frames(n, amp):
    return [np.full(FRAME, amp, dtype=np.float32) for _ in range(n)]


def fake_vad(f):
    return 1.0 if abs(f[0]) > 0.1 else 0.0


def run_seg(seq):
    s, out = Segmenter(fake_vad), []
    for f in seq:
        u = s.feed(f)
        if u is not None:
            out.append(u)
    return out


def test_segmenter_emits_one_utterance_with_preroll():
    out = run_seg(frames(20, 0) + frames(15, 0.5) + frames(30, 0))
    assert len(out) == 1
    assert out[0].size >= 15 * FRAME  # speech + preroll


def test_segmenter_ignores_blips_and_short_noise():
    assert run_seg(frames(20, 0) + frames(2, 0.5) + frames(40, 0)) == []


def test_segmenter_splits_two_utterances():
    out = run_seg(frames(5, 0) + frames(12, .5) + frames(30, 0) + frames(12, .5) + frames(30, 0))
    assert len(out) == 2


def test_segmenter_max_length_cut():
    s = Segmenter(fake_vad, max_utterance_s=1.0)
    outs = [s.feed(f) for f in frames(100, 0.5)]
    assert any(o is not None for o in outs)


@pytest.mark.parametrize("text,cmd", [
    ("Vicktor, open Claude.", "open claude"),
    ("Victor open claude", "open claude"),
    ("Hey Viktor what's the time", "what s the time"),
    ("vic tor stop", "stop"),
])
def test_wake_positive(text, cmd):
    m = match_wake_word(text)
    assert m is not None and m[0] == cmd


@pytest.mark.parametrize("text", ["", "open claude", "what time is it", "the weather is nice"])
def test_wake_negative(text):
    assert match_wake_word(text) is None


def say_to_array(text):
    with tempfile.TemporaryDirectory() as d:
        path = d + "/s.wav"
        subprocess.run(["say", "-o", path, "--data-format=LEI16@16000", text], check=True)
        with wave.open(path) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768


@pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS say")
def test_end_to_end_speech_to_wake():
    """Synthesized speech -> Silero VAD segmenter -> Whisper -> wake word (downloads models)."""
    from backend.voice.speech_to_text import WhisperSTT
    from backend.voice.vad import SileroVAD
    stt = WhisperSTT("base.en")
    for text, expect_wake in [("Vicktor, open Claude Code", True), ("The weather is nice today", False)]:
        audio = np.concatenate([np.zeros(16000, np.float32), say_to_array(text), np.zeros(16000, np.float32)])
        seg, vad, utts = None, SileroVAD(), []
        seg = Segmenter(vad)
        for i in range(0, len(audio) - FRAME, FRAME):
            u = seg.feed(audio[i:i + FRAME])
            if u is not None:
                utts.append(u)
        assert len(utts) == 1, text
        tr = stt.transcribe(utts[0])
        assert (match_wake_word(tr.text) is not None) == expect_wake, tr.text
