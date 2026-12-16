#!/usr/bin/env python3
"""Measured comparison of candidate audio models against what Vicktor uses today. Uses SYNTHETIC speech (our own TTS), so it
measures clarity, speed and mechanics, not how a human really sounds or how real people trail off; say so when you quote it.

  kokoro      Kokoro (Apache-2.0, ONNX int8) vs the current Piper voice: Whisper round-trip word errors (clean and noisy),
              synthesis time per sentence, speech duration. WAV samples are saved to data/eval/ so YOU can listen.
  smartturn   Smart Turn v3.2 (BSD-2) vs the current transcript-based 'unfinished sentence' rules on complete/incomplete
              sentences, plus CPU inference time.
Usage: .venv/bin/python scripts/eval_audio_models.py [kokoro|smartturn|all]"""
import re
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from backend.util import safe_subprocess  # noqa: E402

safe_subprocess.install()
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "eval"
SR = 16000

SENTENCES = [
    "Good evening, Master Vishnu. All systems are running smoothly.",
    "Open Safari and take a screenshot of the dashboard.",
    "DNS translates domain names into numeric addresses so computers can find each other.",
    "I have scheduled your VAPT study session for seven thirty tomorrow morning.",
    "The API returned a four hundred and four error because the endpoint does not exist.",
    "Claude Code finished the review and found three architectural problems.",
    "Your battery is at eighty two percent and the volume is set to thirty.",
    "A firewall filters network traffic according to rules about addresses and ports.",
    "Please check the GitHub repository for failing tests before we deploy anything.",
    "That is a great question, and the short answer is that it depends on the threat model.",
    "Remember the idea: a voice diary with weekly summaries.",
    "Would you like me to continue with the second option, or go back to the first?",
]


def to16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x.astype(np.float32)
    n = int(len(x) * SR / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def save(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def norm(t: str) -> list:
    t = t.lower().replace("-", " ")
    return re.sub(r"[^a-z0-9' ]", " ", t).split()


def wer(ref: list, hyp: list) -> float:
    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(len(ref) + 1), np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    return d[-1, -1] / max(1, len(ref))


NUMBERS = {"404": "four hundred and four", "82": "eighty two", "30": "thirty", "7": "seven"}


def prep(t: str) -> list:
    return [NUMBERS.get(w, w) for w in norm(t)]


def noisy(x: np.ndarray, snr_db: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    p = float(np.mean(x ** 2)) + 1e-12
    n = rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(x)).astype(np.float32)
    return (x + n).astype(np.float32)


def kokoro_eval() -> None:
    from faster_whisper import WhisperModel
    from kokoro_onnx import Kokoro
    from backend.voice.text_to_speech import synth_piper
    k = Kokoro(str(ROOT / "data/models/kokoro/kokoro-v1.0.int8.onnx"), str(ROOT / "data/models/kokoro/voices-v1.0.bin"))
    asr = WhisperModel("base.en", device="cpu", compute_type="int8")          # the same recogniser the assistant uses first

    def hear(x: np.ndarray) -> list:
        segs, _ = asr.transcribe(x, language="en", beam_size=1, vad_filter=False)
        return prep(" ".join(s.text for s in segs))

    engines = {
        "Piper alan (current)": lambda t: (synth_piper(t, "en_GB-alan-medium", 160, 22050), 22050),
        "Kokoro bm_george": lambda t: k.create(t, voice="bm_george", speed=0.95, lang="en-gb"),
        "Kokoro bm_lewis": lambda t: k.create(t, voice="bm_lewis", speed=0.95, lang="en-gb"),
        "Kokoro bm_fable": lambda t: k.create(t, voice="bm_fable", speed=0.95, lang="en-gb"),
    }
    for name, fn in engines.items():
        fn("Warm up.")
        tt, dur, w_clean, w_noisy = [], [], [], []
        for i, s in enumerate(SENTENCES):
            t0 = time.perf_counter()
            x, sr = fn(s)
            tt.append(time.perf_counter() - t0)
            x = np.asarray(x, dtype=np.float32)
            dur.append(len(x) / sr)
            x16 = to16k(x, sr)
            ref = prep(s)
            w_clean.append(wer(ref, hear(x16)))
            w_noisy.append(wer(ref, hear(noisy(x16))))
            if i < 3:
                save(OUT / f"{name.split(' (')[0].replace(' ', '_')}_{i + 1}.wav", x, sr)
        print(f"{name:22} synth/sentence p50 {np.median(tt) * 1000:5.0f} ms  worst {max(tt) * 1000:5.0f} ms | "
              f"speech {np.mean(dur):4.1f} s/sentence | real-time factor {np.sum(tt) / np.sum(dur):.2f} | "
              f"word errors clean {np.mean(w_clean) * 100:4.1f}%  noisy(10 dB) {np.mean(w_noisy) * 100:4.1f}%", flush=True)
    print(f"samples to listen to: {OUT}/ (Piper_alan_*.wav, Kokoro_bm_*_*.wav)")


COMPLETE = ["Open Safari and take a screenshot.", "What time is it in Tokyo right now?", "Please set the volume to thirty.",
            "Explain how a firewall works.", "I think we should use TypeScript for the dashboard.", "Remember the idea for the voice diary.",
            "Can you check my project for failing tests?", "That is all I wanted to ask.", "Switch to Doom and tell me a short joke.",
            "How do I configure the microphone on this Mac?", "Let's start with the backend first.", "Thank you, that is helpful."]
INCOMPLETE = ["Open Safari and then", "What time is it in", "Please set the volume to", "Explain how a firewall",
              "I think we should use TypeScript for the", "Remember the idea for the", "Can you check my project for",
              "That is all I", "Switch to Doom and tell me a", "How do I configure the microphone on", "Let's start with the", "Thank you, that is"]


def smartturn_eval() -> None:
    import onnxruntime as ort
    from faster_whisper.feature_extractor import FeatureExtractor
    from backend.intelligence.conversation import SpeechPatternProcessor
    from backend.voice.text_to_speech import synth_piper
    sess = ort.InferenceSession(str(ROOT / "data/models/smart-turn/smart-turn-v3.2-cpu.onnx"), providers=["CPUExecutionProvider"])
    fe = FeatureExtractor(feature_size=80, chunk_length=8)
    secs = 8

    def prob(audio: np.ndarray) -> float:
        a = audio[-secs * SR:]
        if a.std() > 0:
            a = (a - a.mean()) / (a.std() + 1e-7)                 # zero-mean unit-variance, as the reference does
        a = np.pad(a, (secs * SR - len(a), 0))[-secs * SR:]      # speech END sits at the end of the window: pad at the START
        feats = fe(a, padding=0, chunk_length=secs)[:, :800][None].astype(np.float32)
        out = float(np.asarray(sess.run(None, {"input_features": feats})[0]).reshape(-1)[0])
        return out if 0.0 <= out <= 1.0 else 1 / (1 + np.exp(-out))

    rng = np.random.default_rng(1)
    pad = (rng.normal(0, 0.002, int(0.45 * SR))).astype(np.float32)        # the 450 ms of silence our endpointer waits for
    P = SpeechPatternProcessor()
    rows, times = [], []
    for text, finished in [(t, True) for t in COMPLETE] + [(t, False) for t in INCOMPLETE]:
        x = to16k(synth_piper(text, "en_GB-alan-medium", 160, 22050), 22050)
        x = np.concatenate([x, pad])
        prob(x)
        t0 = time.perf_counter(); p = prob(x); times.append((time.perf_counter() - t0) * 1000)
        heuristic_done = not P.process(text if finished else text).incomplete          # rules see the transcript text only
        rows.append((text, finished, p, heuristic_done))
    for text, finished, p, h in rows:
        print(f"  {'DONE   ' if finished else 'PARTIAL'} smart-turn p(done)={p:4.2f} {'ok ' if (p >= 0.5) == finished else 'MISS'} | rules {'ok ' if h == finished else 'MISS'} | {text}")
    n = len(rows)
    acc_m = sum((p >= 0.5) == f for _, f, p, _ in rows) / n
    acc_h = sum(h == f for _, f, _, h in rows) / n
    print(f"\nSmart Turn accuracy {acc_m * 100:.0f}%  |  current rules accuracy {acc_h * 100:.0f}%  (n={n}; synthetic speech, text without final punctuation for partials)")
    print(f"Smart Turn CPU inference: p50 {np.percentile(times, 50):.0f} ms  p95 {np.percentile(times, 95):.0f} ms  max {max(times):.0f} ms")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("kokoro", "all"):
        kokoro_eval()
    if which in ("smartturn", "all"):
        smartturn_eval()
