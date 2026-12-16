"""Speaker enrollment + verification (SpeechBrain ECAPA-TDNN embeddings, cosine scoring).

Only embeddings are stored (encrypted); raw enrollment audio is never written to disk.
Voice match is for personalization/gating — NOT sufficient authentication for sensitive actions."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from .ml_lock import ML_LOCK

SR = 16000
MIN_SECONDS = 1.0   # shorter clips give unreliable embeddings
DATA = Path(__file__).resolve().parents[2] / "data"


class SpeakerEncoder:
    def __init__(self, savedir: Path = DATA / "models" / "ecapa"):
        import torch
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # older speechbrain
            from speechbrain.pretrained import EncoderClassifier
        self._torch = torch
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(savedir), run_opts={"device": "cpu"})

    def embed(self, audio: np.ndarray) -> np.ndarray:
        with ML_LOCK:
            return self._embed(audio)

    def _embed(self, audio: np.ndarray) -> np.ndarray:
        x = self._torch.from_numpy(audio.astype(np.float32))[None, :]
        with self._torch.no_grad():
            e = self.model.encode_batch(x).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


@dataclass
class Profile:
    name: str
    embeddings: np.ndarray  # (n, d), L2-normalised

    @property
    def centroid(self) -> np.ndarray:
        c = self.embeddings.mean(axis=0)
        return c / (np.linalg.norm(c) + 1e-9)


class ProfileStore:
    def __init__(self, fernet, root: Path = DATA / "profiles"):
        self.f, self.root = fernet, Path(root)

    def _path(self, name: str) -> Path:
        return self.root / f"{''.join(c for c in name if c.isalnum() or c in '-_')}.vprof"

    def save(self, p: Profile) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        buf = io.BytesIO()
        np.save(buf, p.embeddings.astype(np.float32))
        path = self._path(p.name)
        path.write_bytes(self.f.encrypt(buf.getvalue()))
        path.chmod(0o600)

    def load(self, name: str) -> Optional[Profile]:
        path = self._path(name)
        if not path.exists():
            return None
        return Profile(name, np.load(io.BytesIO(self.f.decrypt(path.read_bytes()))))

    def names(self) -> List[str]:
        return sorted(p.stem for p in self.root.glob("*.vprof")) if self.root.exists() else []

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if path.exists():
            path.unlink()
            return True
        return False


@dataclass
class Verdict:
    speaker: Optional[str]   # profile name if accepted
    score: float
    status: str              # "verified" | "uncertain" | "unknown" | "too_short"


class SpeakerVerifier:
    """accept >= threshold; uncertain band = [threshold - margin, threshold)."""

    def __init__(self, encoder, profiles: List[Profile], threshold: float = 0.45, margin: float = 0.10):
        self.encoder, self.profiles = encoder, profiles
        self.threshold, self.margin = threshold, margin

    def verify(self, audio: np.ndarray) -> Verdict:
        if len(audio) < MIN_SECONDS * SR:
            return Verdict(None, 0.0, "too_short")
        e = self.encoder.embed(audio)
        best_name, best = None, -1.0
        for p in self.profiles:
            # blend centroid and best single sample: robust to distance/noise variation
            s = max(cosine(e, p.centroid), float((p.embeddings @ e).max()) - 0.05)
            if s > best:
                best_name, best = p.name, s
        if best >= self.threshold:
            return Verdict(best_name, best, "verified")
        if best >= self.threshold - self.margin:
            return Verdict(None, best, "uncertain")
        return Verdict(None, best, "unknown")


def enroll(encoder, clips: List[np.ndarray], name: str) -> Profile:
    good = [c for c in clips if len(c) >= MIN_SECONDS * SR]
    if len(good) < 3:
        raise ValueError(f"need at least 3 clips of >= {MIN_SECONDS}s, got {len(good)}")
    return Profile(name, np.stack([encoder.embed(c) for c in good]))
