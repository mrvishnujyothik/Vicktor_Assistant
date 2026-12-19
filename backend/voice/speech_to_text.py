"""Local transcription with faster-whisper (CTranslate2, int8 on CPU)."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .ml_lock import ML_LOCK


# A priming prompt is OFF by default. Measured on this Mac's real microphone: with the old example-sentence prompt, 3 of 8
# silent/noise clips came back as the prompt itself ("VAPT, API."), because Whisper continues the prompt when it hears nothing.
# Names are matched by sound afterwards (wake-word aliases such as "Victor"), which cannot invent words. If you set
# `stt_prompt` in config, a clip whose text is only prompt words is rejected (see `validate`).
VOCAB = ("Vicktor, Doom, Master Vishnu. Vicktor, open Safari. Doom, ask Claude to fix the failing tests. "
         "Set the volume to thirty. Take a screenshot. VAPT, API, GitHub, Claude Code.")

# Rejection thresholds, set from measurements (real EMEET silence/noise: invented text had no_speech_prob 0.81-0.86;
# real speech in the same room had 0.04-0.12). Config keys under `stt:` can change them.
NO_SPEECH_P = 0.6          # Whisper thinks this segment is not speech
MIN_LOGPROB = -1.0         # too unsure to trust
MAX_COMPRESSION = 2.4      # repetitive loops
LOW_CONFIDENCE = 0.5       # below this the assistant should ask "did you mean" instead of acting


def normalize_peak(audio: np.ndarray, target: float = 0.6, max_gain: float = 24.0, floor: float = 0.006) -> np.ndarray:
    """Bring quiet / distant speech up to a healthy level for recognition (never boosts silence into noise)."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < floor:                     # below this it is room noise, not a quiet voice: boosting it would only invent words
        return audio
    return (audio * min(max_gain, target / peak)).astype(np.float32)


def audio_stats(audio: np.ndarray, sr: int = 16000) -> dict:
    """What the microphone actually delivered: loudness, peak, clipping, length."""
    a = audio.astype(np.float32)
    if a.size == 0:
        return {"seconds": 0.0, "rms_dbfs": -120.0, "peak": 0.0, "clipped": 0.0}
    rms = float(np.sqrt(np.mean(a ** 2)))
    return {"seconds": round(a.size / sr, 2), "rms_dbfs": round(20 * math.log10(max(rms, 1e-9)), 1),
            "peak": round(float(np.max(np.abs(a))), 3), "clipped": round(float(np.mean(np.abs(a) >= 0.99)), 4)}


def _words(text: str) -> list:
    import re
    return [{"victor": "vicktor"}.get(w, w) for w in re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()]


def prompt_only(text: str, prompt: str) -> bool:
    """True when the text is nothing but words from the priming prompt: the model repeated the prompt, nobody said it."""
    if not prompt:
        return False
    pw, tw = set(_words(prompt)), _words(text)
    return bool(tw) and all(w in pw for w in tw) and len(tw) <= 6


class MlxWhisper:
    """Runs a Whisper model on the Mac's GPU (mlx-whisper) behind the same .transcribe() shape as faster-whisper,
    so the rest of the recogniser does not care which one it talks to. Measured on the M4: small.en 0.60 s median
    (0.94 s on CPU) and a much shorter worst case (1.7 s vs 5.2 s)."""

    def __init__(self, repo: str):
        import mlx_whisper                                    # noqa: F401  (ImportError -> caller falls back to CPU)
        self.mlx, self.repo = mlx_whisper, repo

    def transcribe(self, audio, language="en", initial_prompt=None, **_ignored):
        from types import SimpleNamespace
        kw = {"initial_prompt": initial_prompt} if initial_prompt else {}
        out = self.mlx.transcribe(audio, path_or_hf_repo=self.repo, language=language,
                                  condition_on_previous_text=False, verbose=None, **kw)
        segs = [SimpleNamespace(text=x.get("text", ""), no_speech_prob=float(x.get("no_speech_prob", 0.0)),
                                avg_logprob=float(x.get("avg_logprob", -1.0)),
                                compression_ratio=float(x.get("compression_ratio", 0.0)))
                for x in out.get("segments", [])]
        return iter(segs), SimpleNamespace(language=out.get("language", language))


@dataclass
class Transcript:
    text: str
    language: str
    seconds: float  # processing time
    confidence: float = 1.0   # 0-1, how sure the recogniser is (mean per-segment probability)
    second_opinion: bool = False   # the bigger model re-checked a doubtful clip
    quality: str = "ok"            # ok | low (unsure: ask) | rejected (not speech)
    reasons: tuple = ()            # why segments or the whole clip were thrown away
    models_agree: Optional[bool] = None   # both models heard the same words (None = only one ran)
    no_speech: float = 0.0         # highest no-speech probability among the segments


class WhisperSTT:
    """Fast model first; when it is unsure, a bigger model gets a second look. That keeps clear speech at ~0.3 s and
    spends the extra ~0.7 s only on the clips that would otherwise be misunderstood (noisy, distant, accented)."""

    multilingual, multi, multi_name = False, None, "small"     # class defaults: Kannada+English model is optional
    prompt, short_clip_s = "", 0.0
    th = {"no_speech": NO_SPEECH_P, "logprob": MIN_LOGPROB, "compression": MAX_COMPRESSION, "low": LOW_CONFIDENCE}

    def __init__(self, model: str = "base.en", language: str = "en", second: str = "small.en", retry_below: float = 0.72,
                 prompt: str = "", short_clip_s: float = 0.0, th: Optional[dict] = None, cpu_threads: int = 0, second_mlx: str = ""):
        from faster_whisper import WhisperModel
        self.language, self.retry_below, self.second_name = language, retry_below, second
        self.prompt = prompt or ""                    # optional priming text; empty = the model hears only the audio
        self.short_clip_s = short_clip_s              # clips shorter than this ALWAYS get the bigger model's opinion (costs ~0.9 s; off by default: it
                                                      # only re-checks doubtful clips, measured 0.26 s vs 1.15 s per short clip)
        self.th = {"no_speech": NO_SPEECH_P, "logprob": MIN_LOGPROB, "compression": MAX_COMPRESSION, "low": LOW_CONFIDENCE, **(th or {})}
        self.model = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
        self.big = None
        self.multi, self.multi_name, self.multilingual = None, "small", False   # Kannada+English: a multilingual model, loaded on demand
        if second and second != model:
            self.cpu_threads, self.second_mlx, self.second_backend = cpu_threads, second_mlx, "loading"
            threading.Thread(target=self._load_big, args=(second,), daemon=True, name="stt-second").start()

    def _load_big(self, name: str) -> None:
        try:
            m = None
            repo = getattr(self, "second_mlx", "")
            if repo:
                try:
                    m = MlxWhisper(repo)
                    with ML_LOCK:                             # warm-up: the first call loads the weights onto the GPU
                        list(m.transcribe(np.zeros(8000, dtype=np.float32))[0])
                    self.second_backend = "mlx"
                except Exception as e:
                    print(f"MLX second opinion unavailable ({type(e).__name__}); using the CPU model instead", flush=True)
                    m = None
            if m is None:
                from faster_whisper import WhisperModel
                m = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=getattr(self, "cpu_threads", 0))
                self.second_backend = "cpu"
            with ML_LOCK:
                self.big = m
        except Exception:
            self.big = None                                   # offline / no download: the fast model alone is fine

    def set_multilingual(self, on: bool) -> None:
        """Kannada mode: use a multilingual model with automatic language choice, so Kannada, English and mixed speech work."""
        self.multilingual = bool(on)
        if on and self.multi is None:
            threading.Thread(target=self._load_multi, daemon=True, name="stt-multi").start()

    def _load_multi(self) -> None:
        try:
            from faster_whisper import WhisperModel
            m = WhisperModel(self.multi_name, device="cpu", compute_type="int8")
            with ML_LOCK:
                self.multi = m
        except Exception:
            self.multi = None

    def transcribe(self, audio: np.ndarray) -> Transcript:
        with ML_LOCK:
            t0 = time.time()
            audio = normalize_peak(audio.astype(np.float32))
            if self.multilingual and self.multi is not None:
                tr = self._run(self.multi, audio, auto=True)
                tr.seconds = time.time() - t0
                return tr
            tr = self._run(self.model, audio)
            seconds = len(audio) / 16000
            want_second = self.big is not None and seconds < 30 and tr.quality != "rejected" and (
                (tr.text.strip(" .") and tr.confidence < self.retry_below) or (tr.text.strip(" .") and seconds < self.short_clip_s))
            if want_second:
                tr2 = self._run(self.big, audio)
                agree = _words(tr.text) == _words(tr2.text)
                if tr2.quality == "rejected" and tr.quality != "rejected":
                    pass                                          # the bigger model hears no speech: keep the first, flagged below
                elif tr2.text.strip(" .") and tr2.confidence >= tr.confidence - 0.02:
                    tr = Transcript(tr2.text, tr2.language, 0.0, tr2.confidence, True, tr2.quality, tr2.reasons, agree, tr2.no_speech)
                tr.models_agree = agree
                if not agree and tr.confidence < self.th["low"] + 0.2:
                    tr.quality = "low"                            # two models heard different words and neither is sure
            tr.seconds = time.time() - t0
            return tr

    def validate(self, segs) -> tuple:
        """Keep only segments that are acoustically speech. Returns (kept segments, reasons for dropping the others)."""
        kept, why = [], []
        for x in segs:
            t = x.text.strip()
            if not any(c.isalnum() for c in t):
                why.append("no words")
            elif x.no_speech_prob > self.th["no_speech"]:
                why.append(f"no-speech {x.no_speech_prob:.2f}")
            elif x.avg_logprob < self.th["logprob"] and x.no_speech_prob > 0.3:
                why.append(f"unsure {x.avg_logprob:.2f}")
            elif x.avg_logprob < -1.5:
                why.append(f"very unsure {x.avg_logprob:.2f}")
            elif getattr(x, "compression_ratio", 0.0) > self.th["compression"]:
                why.append("repetition loop")
            else:
                kept.append(x)
        return kept, why

    def _run(self, model, audio: np.ndarray, auto: bool = False) -> Transcript:
        t0 = time.time()
        segs, info = model.transcribe(
            audio, language=None if auto else self.language, beam_size=3, vad_filter=False, condition_on_previous_text=False,
            initial_prompt=(self.prompt or None) if not auto else None)
        segs = list(segs)
        kept, why = self.validate(segs)
        text = " ".join(x.text.strip() for x in kept).strip()
        conf = (sum(math.exp(x.avg_logprob) for x in kept) / len(kept)) if kept else 0.0
        nsp = max((x.no_speech_prob for x in segs), default=0.0)
        quality = "ok"
        if not text or prompt_only(text, self.prompt):
            text, quality = "", "rejected"
            if self.prompt and kept:
                why.append("repeated the prompt")
        elif conf < self.th["low"]:
            quality = "low"
        return Transcript(text, info.language, time.time() - t0, round(conf, 3), False, quality, tuple(why), None, round(nsp, 2))
