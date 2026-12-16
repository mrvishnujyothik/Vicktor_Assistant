import shutil

import numpy as np
import pytest

from backend.security.secrets_manager import get_fernet
from backend.voice.assistant import Assistant
from backend.voice.audio_manager import AudioManager
from backend.voice.listener import Heard
from backend.voice.speaker_identity import (Profile, ProfileStore, SpeakerVerifier, Verdict, cosine, enroll)
from backend.voice.wake_word import match_wake_word
from backend.intelligence.response_generator import Responder
from tests.test_audio import CFG, EMEET, FakeSD, TR
from tests.test_phase3 import NOW, Spk
from tests.test_phase2 import say_to_array

SR = 16000


class FakeEnc:
    """Embeds a clip by its constant amplitude -> two 'voices' are orthogonal-ish directions."""
    def embed(self, a):
        v = np.array([1.0, 0.05, 0.0]) if a[0] > 0 else np.array([0.0, 0.05, 1.0])
        return v / np.linalg.norm(v)


def clip(sign, secs=1.5):
    return np.full(int(secs * SR), sign * 0.1, np.float32)


def test_enroll_requires_enough_good_clips():
    with pytest.raises(ValueError):
        enroll(FakeEnc(), [clip(1)] * 2, "me")
    with pytest.raises(ValueError):
        enroll(FakeEnc(), [clip(1, 0.3)] * 5, "me")
    assert enroll(FakeEnc(), [clip(1)] * 3, "me").embeddings.shape == (3, 3)


def test_verify_accepts_owner_rejects_other_and_short():
    prof = enroll(FakeEnc(), [clip(1)] * 4, "me")
    v = SpeakerVerifier(FakeEnc(), [prof])
    assert v.verify(clip(1)).status == "verified" and v.verify(clip(1)).speaker == "me"
    assert v.verify(clip(-1)).status == "unknown"
    assert v.verify(clip(1, 0.4)).status == "too_short"


def test_profile_encrypted_roundtrip_and_delete(tmp_path):
    f = get_fernet(tmp_path, use_keychain=False)
    store = ProfileStore(f, tmp_path / "profiles")
    prof = Profile("me", np.eye(3, dtype=np.float32))
    store.save(prof)
    raw = (tmp_path / "profiles" / "me.vprof").read_bytes()
    assert b"NUMPY" not in raw                      # ciphertext, not a plain .npy
    assert (tmp_path / "profile.key").stat().st_mode & 0o777 == 0o600
    assert np.allclose(store.load("me").embeddings, prof.embeddings)
    assert store.names() == ["me"]
    assert store.delete("me") and store.load("me") is None
    # key persists across instances
    tok = f.encrypt(b"x")
    assert get_fernet(tmp_path, use_keychain=False).decrypt(tok) == b"x"


class FakeVerifier:
    def verify(self, audio):
        return Verdict(None, 0, "unknown")


def gated_asst():
    am = AudioManager(dict(CFG, follow_up_window_s=8), FakeSD(EMEET), transports=TR)
    spk = Spk()
    return Assistant(am, None, None, spk, Responder(client=None, now=NOW), match_wake_word,
                     clock=lambda: 0.0, log=lambda *x: None, verifier=FakeVerifier()), spk


def H(text, woke, cmd, spk, status):
    return Heard(text, woke, cmd, 1.0, 0.1, 0.1, spk, 0.9, status)


def test_gate_blocks_unknown_voice_but_allows_owner():
    a, spk = gated_asst()
    a.handle(H("Vicktor what time is it", True, "what time is it", None, "unknown"))
    assert spk.said == ["I don't recognise that voice, so I won't act on it."] or "recognise" in spk.said[0]
    spk.said.clear()
    a.handle(H("Vicktor what time is it", True, "what time is it", "owner", "verified"))
    assert spk.said == ["It's 3:05 PM."]


def test_gate_blocks_unknown_stop_only_when_clearly_other_person():
    a, spk = gated_asst()
    a.handle(H("Vicktor stop", True, "stop", None, "unknown"))
    assert spk.stopped == 0
    a.handle(H("Vicktor stop", True, "stop", None, "too_short"))
    assert spk.stopped == 1


@pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS say")
def test_real_models_separate_voices():
    """ECAPA on distinct synthetic voices: enrolled voice accepted on new text, others rejected."""
    from backend.voice.speaker_identity import SpeakerEncoder
    from backend.voice.speech_to_text import WhisperSTT  # noqa: F401 (keeps import path honest)
    import subprocess, tempfile, wave
    def speak(voice, text):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["say", "-v", voice, "-o", d + "/a.wav", "--data-format=LEI16@16000", text], check=True)
            with wave.open(d + "/a.wav") as w:
                return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    enc = SpeakerEncoder()
    train = ["Open my development environment now.", "The quick brown fox jumps over the lazy dog.",
             "Remind me to review the security report tomorrow.", "Please summarize today's work for me.",
             "Continue the project from where we stopped."]
    prof = enroll(enc, [speak("Samantha", t) for t in train], "owner")
    ver = SpeakerVerifier(enc, [prof], 0.45)
    own = ver.verify(speak("Samantha", "Vicktor, what is on my calendar for this afternoon?"))
    others = [ver.verify(speak(v, "Vicktor, what is on my calendar for this afternoon?"))
              for v in ("Daniel", "Fred", "Karen")]
    print("own", own, "others", others)
    assert own.status == "verified"
    assert all(o.status != "verified" for o in others)
