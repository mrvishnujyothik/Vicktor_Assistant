"""Offline TTS via macOS `say`, played on the selected output device (interruptible)."""
from __future__ import annotations

import os
import queue
import re
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .ml_lock import ML_LOCK

from .audio_manager import AudioManager


def _default_synth(text, voice, rate, sr, effect=None, pitch=1.0, pbas=None, params=None):
    if effect or pitch != 1.0 or pbas is not None:
        from .voice_effects import synth_with_effect
        return synth_with_effect(text, voice, rate, sr, effect, pitch, pbas, params)
    return synth(text, voice, rate, sr)

_VOICES: Optional[set] = None


def installed_voices() -> set:
    """Names of installed macOS voices (`say` silently falls back to the default for unknown names)."""
    global _VOICES
    if _VOICES is None:
        try:
            out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10).stdout
            names = set()
            for ln in out.splitlines():  # e.g. "Daniel (English (UK))   en_GB   # Hello!" or "Milena  ru_RU  # ..."
                m = re.match(r"^(.*?)\s+[a-z]{2,3}[_-][A-Za-z0-9]+\s+#", ln)
                if m:
                    names.add(m.group(1).strip())
                    names.add(m.group(1).split(" (")[0].strip())  # base name `say -v` also accepts
            _VOICES = names
        except Exception:
            _VOICES = set()
    return _VOICES


_SENT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list:
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]


PIPER_DIR = Path(__file__).resolve().parents[2] / "data" / "models" / "piper"
_PIPER: dict = {}


def piper_available(name: str) -> bool:
    return (PIPER_DIR / f"{name}.onnx").exists()


def synth_piper(text: str, name: str, rate: int = 160, sr: int = 44100) -> np.ndarray:
    with ML_LOCK:
        return _synth_piper(text, name, rate, sr)


def _synth_piper(text: str, name: str, rate: int = 160, sr: int = 44100) -> np.ndarray:
    """Neural TTS (Piper). Far less robotic than `say`; rate maps to length_scale (160 wpm = 1.0)."""
    from piper import PiperVoice, SynthesisConfig
    if name not in _PIPER:
        _PIPER[name] = PiperVoice.load(str(PIPER_DIR / f"{name}.onnx"))
    v = _PIPER[name]
    chunks = list(v.synthesize(text, SynthesisConfig(length_scale=160.0 / max(60, rate))))
    y = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32) if chunks else np.zeros(1, np.float32)
    src = chunks[0].sample_rate if chunks else v.config.sample_rate
    if src != sr:  # 2x upsample of a band-limited signal: linear interp is fine for speech here
        y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * sr / src)), np.arange(len(y)), y).astype(np.float32)
    return y


def synth(text: str, voice: Optional[str] = None, rate: int = 185, sr: int = 22050) -> np.ndarray:
    """Render text to float32 mono samples: `piper:<model>` voices use Piper, anything else macOS `say`."""
    if voice and voice.startswith("piper:"):
        return synth_piper(text, voice[6:], rate, sr)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = ["say", "-o", path, f"--data-format=LEI16@{sr}", "-r", str(rate)]
        if voice:
            cmd += ["-v", voice]
        subprocess.run(cmd + ["--", text], check=True, capture_output=True, timeout=60)
        with wave.open(path) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        return pcm.astype(np.float32) / 32768
    finally:
        os.unlink(path)


class Speaker:
    """Speaks sentence by sentence (first audio starts after one short sentence is rendered)."""

    def __init__(self, am: AudioManager, synth_fn=_default_synth, sr: int = 44100):
        self.am, self.synth, self.sr = am, synth_fn, sr
        self._stop = threading.Event()
        self._speaking = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.persona = None  # a Persona overrides the voice settings in the config
        self.on_speaking = None  # optional callback(bool): audio started / finished (drives the UI)
        self.on_unspoken = None  # optional callback(text): no speaker could play this sentence (show / notify it instead)
        self.lang_voice = None   # (voice, rate) overrides the persona voice, e.g. the macOS Kannada voice
        self.rate_scale = 1.0    # voice-mode / 'speak slowly' multiplier on the speaking rate

    def set_persona(self, persona) -> None:
        self.persona = persona

    def _pick(self):
        """-> (voice, rate, pbas, pitch) for the active persona: accent option + your saved tuning."""
        from .voice_tuning import load_tuning
        c, p = self.am.config, self.persona
        if self.lang_voice:
            return self.lang_voice[0], int(self.lang_voice[1] * self.rate_scale), None, 1.0
        if p is None:
            return c.get("tts_voice"), int(int(c.get("tts_rate_wpm", 185)) * self.rate_scale), None, 1.0
        t = load_tuning(p.key)
        voice, rate, pbas, pitch = p.voice, p.rate, p.pbas, p.pitch
        if voice and voice.startswith("piper:") and not piper_available(voice[6:]):
            voice, pbas = p.fallback_voice or "Daniel", p.fallback_pbas
            pitch = 1.0 if p.fallback_pbas is not None or p.key == "vicktor" else pitch
        have = installed_voices()
        want = t.get("voice")
        if want and want in have:                                    # explicit voice from the tuner
            voice = want
            for name, pb, pt in p.accent_voices:
                if name == want:
                    pbas, pitch = pb, pt
        elif p.accent_voices and c.get("accent", False):
            for name, pb, pt in p.accent_voices:
                if name in have:
                    voice, pbas, pitch = name, pb, pt
                    break
        rate = int(int(t.get("rate", rate)) * self.rate_scale)
        pitch = max(0.7, min(1.2, pitch * float(t.get("pitch_mult", 1.0))))
        return voice, rate, pbas, pitch

    def _voice(self):
        voice, rate, _, _ = self._pick()
        return voice, rate

    def _fx(self) -> dict:
        c, p = self.am.config, self.persona
        if self.lang_voice:
            return {}
        if p is None:
            effect, pitch, pbas = c.get("tts_effect"), float(c.get("tts_pitch", 1.0)), None
        else:
            _, _, pbas, pitch = self._pick()
            effect = p.effect
        out = {"effect": effect, "pitch": pitch}
        if pbas is not None:
            out["pbas"] = pbas
        if p is not None:
            from .voice_tuning import fx_params
            fp = fx_params(p.key)
            if fp:
                out["params"] = fp
        return out if (effect or pitch != 1.0 or pbas is not None) else {}

    def warm(self, personas) -> None:
        """Load every persona's voice model once, so switching voices later is instant."""
        keep = self.persona
        try:
            for p in personas:
                self.set_persona(p)
                voice, rate = self._voice()
                self.synth("Ready.", voice, rate, self.sr, **self._fx())
        except Exception as e:
            print(f"voice warm-up skipped: {e}", flush=True)
        finally:
            self.persona = keep

    @property
    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def say(self, text: str, block: bool = False) -> None:
        self.say_stream(split_sentences(text), block)

    def say_stream(self, sentences: Iterable[str], block: bool = False) -> None:
        """Speak sentences as they arrive (e.g. from a streaming LLM). The next sentence is synthesised
        while the current one plays, so there is no gap and first audio starts after one short sentence."""
        self.stop()
        self._stop.clear()
        self._thread = threading.Thread(target=self._pipeline, args=(sentences,), daemon=True, name="tts")
        self._thread.start()
        if block:
            self._thread.join()

    def _pipeline(self, sentences: Iterable[str]) -> None:
        stop, q = self._stop, queue.Queue(maxsize=2)

        def produce() -> None:
            try:
                for sent in sentences:
                    if stop.is_set():
                        break
                    if not sent or not sent.strip():
                        continue
                    voice, rate = self._voice()
                    audio = self.synth(sent, voice, rate, self.sr, **self._fx())
                    while not stop.is_set():
                        try:
                            q.put((audio, sent), timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except Exception as e:
                print(f"TTS error: {e}", flush=True)
            finally:
                while True:
                    try:
                        q.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        if stop.is_set():
                            break

        threading.Thread(target=produce, daemon=True, name="tts-synth").start()
        try:
            while not stop.is_set():
                try:
                    audio = q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if audio is None:
                    break
                audio, sent = audio
                if not self._speaking.is_set() and self.on_speaking:
                    self.on_speaking(True)
                self._speaking.set()
                if not self._play_with_failover(audio, stop) and not stop.is_set() and self.on_unspoken:
                    self.on_unspoken(sent)                       # no speaker worked: the words still reach you as text
        except Exception as e:
            print(f"TTS error: {e}", flush=True)
        finally:
            was = self._speaking.is_set()
            self._speaking.clear()
            if was and self.on_speaking:
                self.on_speaking(False)

    def _play_with_failover(self, audio: np.ndarray, stop: threading.Event) -> bool:
        """Play on the best speaker; if it fails (unplugged mid-sentence, Bluetooth dropped) replay the sentence on the next one.
        True = it was played (or you interrupted); False = no speaker could play it."""
        tried = set()
        for _ in range(4):
            cands = [c for c in self.am.output_candidates() if c.name not in tried]
            if not cands:
                break
            dev = cands[0]
            try:
                self._play(audio, dev, stop)
                self.am.note_active("output", dev)
                return True
            except Exception as e:
                if stop.is_set():
                    return True
                tried.add(dev.name)
                self.am.mark_bad("output", dev)
                nxt = cands[1].name if len(cands) > 1 else None
                self.am.emit("fallback" if nxt else "output_failed", side="output", failed=dev.name, to=nxt, error=type(e).__name__)
                try:
                    self.am.refresh()                          # let PortAudio forget the vanished device
                except Exception:
                    pass
        self.am.note_active("output", None)
        return False

    def _play(self, audio: np.ndarray, dev, stop: threading.Event) -> None:
        """Play one rendered sentence. The thread that opens the stream is the only one that touches or closes it:
        stop() just raises the flag and we abort between 40 ms chunks (the old shared sd.play()/sd.stop() let two
        threads close the same stream, which corrupted memory and crashed the process)."""
        sd = self.am._sd
        if not hasattr(sd, "OutputStream"):            # test doubles
            sd.play(audio, samplerate=self.sr, device=dev.index)
            end, waited = len(audio) / self.sr, 0.0
            while waited < end + 0.03 and not stop.is_set():
                stop.wait(0.02)
                waited += 0.02
            if stop.is_set():
                sd.stop()
            return
        chunk = int(self.sr * 0.04)
        with self.am.pa_lock:
            with sd.OutputStream(samplerate=self.sr, device=dev.index, channels=1, dtype="float32", latency="low") as out:
                aborted = False
                for i in range(0, len(audio), chunk):
                    if stop.is_set():
                        out.abort()
                        aborted = True
                        break
                    out.write(np.ascontiguousarray(audio[i:i + chunk], dtype=np.float32).reshape(-1, 1))
                if not aborted:
                    out.stop()                          # let the buffered tail finish playing

    def stop(self) -> None:
        """Interrupt speech immediately."""
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
