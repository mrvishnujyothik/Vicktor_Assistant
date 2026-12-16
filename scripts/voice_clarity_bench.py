"""Objective voice-clarity check: transcribe each persona's speech with Whisper (optionally with added
noise) and report word error rate. Usage: python scripts/voice_clarity_bench.py [SNR_dB, e.g. 6]
Lower WER = clearer. Re-run after changing voices/effects."""
import sys
import re
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.voice import voice_effects as new
from backend.voice.text_to_speech import synth
from backend.intelligence.personas import PERSONAS
from faster_whisper import WhisperModel
import warnings; warnings.filterwarnings("ignore")
M = WhisperModel("base.en", device="cpu", compute_type="int8")
S = ["Certainly. Your next meeting begins this afternoon with the security team.",
     "Please open the project folder and start the development server.",
     "The weather tomorrow looks cloudy with a chance of light rain.",
     "I have saved your notes and scheduled a reminder for the morning.",
     "Remember to review the penetration test report before tomorrow morning.",
     "I have opened the repository and found three failing unit tests.",
     "The firewall configuration blocks every inbound connection except secure web traffic.",
     "Would you like me to summarise today's progress and list the open tasks?"]
def norm(t): return re.sub(r"[^a-z0-9 ]", "", t.lower().replace("-", " ")).split()
def wer(ref, hyp):
    r, h = norm(ref), norm(hyp); d = np.zeros((len(r)+1, len(h)+1), int)
    d[:,0] = range(len(r)+1); d[0,:] = range(len(h)+1)
    for i in range(1,len(r)+1):
        for j in range(1,len(h)+1):
            d[i,j] = min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1]+(r[i-1]!=h[j-1]))
    return d[-1,-1]/len(r)
rng = np.random.default_rng(0)
SNR = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
def stt(y, sr):
    if SNR < 100:
        sig = np.sqrt(np.mean(y**2)); y = y + rng.normal(0, sig/10**(SNR/20), len(y)).astype(np.float32)
    n = int(len(y)*16000/sr); y16 = np.interp(np.linspace(0,len(y)-1,n), np.arange(len(y)), y).astype(np.float32)
    segs,_ = M.transcribe(y16, language="en", beam_size=1); return " ".join(s.text for s in segs)
def run(name, fn, sr):
    ws = [wer(t, stt(fn(t), sr)) for t in S]; print(f"{name:34s} WER {100*np.mean(ws):5.1f}%  per-sentence {[round(100*w) for w in ws]}", flush=True)
D, V = PERSONAS["doom"], PERSONAS["vicktor"]
run("plain voice (reference)", lambda t: synth(t, "Daniel", 170, 22050), 22050)
run("NEW vicktor (44.1k)", lambda t: new.synth_with_effect(t, V.voice, V.rate, 44100, V.effect, V.pitch, V.pbas), 44100)
run("NEW doom (44.1k)", lambda t: new.synth_with_effect(t, D.voice, D.rate, 44100, D.effect, D.pitch, D.pbas), 44100)
