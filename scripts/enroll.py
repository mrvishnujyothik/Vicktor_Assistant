#!/usr/bin/env python3
"""Enroll your voice: python scripts/enroll.py [--status | --delete | --name owner]"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.util import safe_subprocess  # noqa: E402

safe_subprocess.install()      # no fork(): avoids the libomp/PyTorch atfork crash on macOS
from backend.security.secrets_manager import get_fernet  # noqa: E402
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.voice.speaker_identity import MIN_SECONDS, ProfileStore, SpeakerEncoder, enroll  # noqa: E402
from backend.voice.vad import FRAME, SR, Segmenter, SileroVAD  # noqa: E402

PHRASES = [
    "Vicktor, open my development environment.",
    "The quick brown fox jumps over the lazy dog.",
    "Remind me to review the security report tomorrow morning.",
    "Please summarize today's work and list the open tasks.",
    "I would like to continue the project from where we stopped.",
    "My voice is my password, and this is how I normally talk.",
]


def record_utterance(am, vad, timeout=12.0):
    seg, out = Segmenter(vad, end_silence_ms=900), None
    dev = am.input_device()
    import queue
    q = queue.Queue()
    with am._sd.InputStream(device=dev.index, samplerate=SR, channels=1, blocksize=FRAME,
                            dtype="float32", callback=lambda i, f, t, s: q.put(i[:, 0].copy())):
        import time
        end = time.time() + timeout
        while time.time() < end and out is None:
            try:
                out = seg.feed(q.get(timeout=0.5))
            except queue.Empty:
                pass
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="owner")
    p.add_argument("--status", action="store_true")
    p.add_argument("--delete", action="store_true")
    p.add_argument("--keyboard", action="store_true", help="press Enter for each phrase instead of hands-free voice prompts")
    a = p.parse_args()
    store = ProfileStore(get_fernet())
    if a.status:
        print("Profiles:", store.names() or "none"); return
    if a.delete:
        print("Deleted." if store.delete(a.name) else "No such profile."); return
    am = AudioManager()
    print(f"Microphone: {am.input_device().name}. Loading models...")
    enc, vad = SpeakerEncoder(), SileroVAD()
    clips = []
    speaker = None
    if not a.keyboard:                                   # hands-free: Vicktor speaks each prompt, then listens
        from backend.intelligence.personas import PERSONAS
        from backend.voice.text_to_speech import Speaker
        speaker = Speaker(am)
        speaker.set_persona(PERSONAS["vicktor"])
        speaker.say("Master Vishnu, I will now learn your voice. After each prompt, say the phrase in your normal voice.", block=True)
    print(f"Read each phrase aloud in your normal voice, at your normal distance. Need {len(PHRASES)} clips.")
    for i, ph in enumerate(PHRASES, 1):
        while True:
            print(f"\n[{i}/{len(PHRASES)}] Say:  \"{ph}\"", flush=True)
            if speaker:
                speaker.say(f"Phrase {i}. Say: {ph}", block=True)
                time.sleep(0.5)
            else:
                input("   Press Enter, then speak... ")
            x = record_utterance(am, vad)
            if x is None or len(x) < MIN_SECONDS * SR:
                print("   Too short or not heard - try again.")
                if speaker: speaker.say("I did not catch that. Once more.", block=True)
                continue
            clips.append(x); print(f"   Got {len(x)/SR:.1f}s."); break
    prof = enroll(enc, clips, a.name)
    store.save(prof)
    sims = prof.embeddings @ prof.embeddings.T
    print(f"\nSaved encrypted profile '{a.name}' ({len(clips)} samples). "
          f"Self-consistency: {sims[np.triu_indices(len(clips), 1)].mean():.2f} (higher is better; ~0.6+ is good).")
    print("Raw recordings were not saved. Delete anytime with: scripts/enroll.py --delete")


if __name__ == "__main__":
    main()
