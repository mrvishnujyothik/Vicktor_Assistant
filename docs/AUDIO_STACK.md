# Audio & conversation stack: evaluation, decisions, plan

Written 2026-12-16 against this repository. Package facts (version, release date, licence) were read from PyPI metadata on that day;
behaviour claims about *our* pipeline come from the tests and benchmarks named below. Nothing here is marketing copy: where something
was not measured, it says so.

## 1. Architecture (what runs today)

```mermaid
flowchart LR
  subgraph Mac["Everything left of Claude stays on this Mac"]
    MIC["Any microphone<br/>EMEET / Bluetooth / USB / wired / built-in"] --> AM["AudioManager<br/>auto · preferred · manual, failover, hot-plug"]
    AM --> VAD["Silero VAD"] --> STT["STT provider chain<br/>faster-whisper (2-pass)"]
    STT --> ID["SpeechBrain speaker check<br/>(your voice only)"]
    ID --> CONV["Conversation layer<br/>fillers · corrections · false starts · hold/resume<br/>topics · interruptions · state machine"]
    CONV --> ACT["Allow-listed Mac actions"]
    CONV --> NOTE["Compact conversation note"]
    TTS["TTS: Piper neural → macOS say<br/>sentence by sentence"] --> AM2["AudioManager output<br/>failover → text + notification"]
  end
  NOTE -->|text only| CL["Claude (your Claude Code login)<br/>Vicktor = haiku · Doom = opus"]
  CL -->|streamed sentences| TTS
  AM2 --> SPK["Any speaker / headset / monitor"]
  SPK -. "talk-over: you speak → playback stops" .-> VAD
  USAGE["UsageTracker<br/>daily counts + caps"] -.-> STT
  USAGE -.-> CL
```
Audio never leaves the Mac. Only the *text* of what you asked goes to Claude; the dashboard's **Privacy & usage** card says so and counts it.

## 2. Technology comparison

| Technology | Latest (PyPI, 2026-12-16) | Licence | What it would give us | Decision |
|---|---|---|---|---|
| **Pipecat** (voice orchestration) | 1.18.0, 2026-12-05 | BSD-2-Clause | A framework for the same pipeline we already have | **Not adopted.** Our pipeline already streams STT → Claude → incremental TTS with barge-in, a state machine and measured latency. Swapping the framework is a rewrite with no measured gain and many new dependencies. Revisit for phone/WebRTC transport. |
| **LiveKit Agents** | 1.9.3, 2026-12-14 | Apache-2.0 | Remote / multi-device audio over WebRTC (needs a LiveKit server, which can be self-hosted) | **Not adopted now.** Useful only for the planned phone (Galaxy A56) remote mic/speaker. Revisit then. |
| **sherpa-onnx** | 2.0.4, 2026-12-09 | Apache-2.0 | One runtime for STT, TTS, VAD, speaker ID, diarization, enhancement | **Not adopted.** Overlaps four things that already work. Best candidate for the *secondary STT/TTS* slots once you approve a model download. |
| **faster-whisper** | 1.2.1, 2025-10-31 | MIT | Local STT (CTranslate2) | **In use** (two-pass: `base.en`, `small.en` for doubtful clips). Median STT 0.33 s measured. |
| **whisper.cpp** (via pywhispercpp) | 1.5.1, 2026-08-22 | MIT | Same models, another runtime | **Not adopted.** Similar speed class; a second Whisper runtime adds upkeep without a measured benefit. |
| **openWakeWord** | 0.6.0, **2024-02-11** | Apache-2.0 (code; check each pretrained model's own licence before commercial use) | Dedicated wake-word model | **Only its bundled Silero VAD helper is used.** "Vicktor"/"Doom" are detected from the transcript (reliable at ~0.3 s). A trained custom wake model would avoid transcribing every utterance, but needs training data and the project has had no release since Feb 2024. Follow-up, not now. |
| **Silero VAD** | silero-vad 6.3, 2026-11-23 | MIT | Speech detection | **In use** via openWakeWord's older copy. Low-risk follow-up: switch to the maintained package. |
| **Smart Turn** (end-of-turn model) | model, not a PyPI package | BSD-2-Clause (per its repo) | Better "has this person finished?" than silence + rules | **Evaluated 2026-12-16: not adopted.** 54% on complete/incomplete sentences against 83% for the current rules (synthetic speech), about 13 ms per check. See section 5. |
| **Kokoro TTS** | kokoro 0.9.4 (2025-04-05); kokoro-onnx 0.6.1 (2026-08-19) | Apache-2.0 | A second local neural voice; **no GPL dependency** (see below) | **Evaluated 2026-12-16: not adopted as the default.** Slightly clearer on clean speech, about 5x slower to first audio, worse under noise. English-centric: it does not solve Kannada. |
| **DeepFilterNet** | 0.5.6, **2023-08-31** | MIT | Mic noise suppression | **Not adopted.** Unmaintained since 2023; the EMEET already does hardware echo/noise handling; aggressive suppression can remove your voice. Measured need: none (STT in added noise: ~5% word errors). |
| **pyannote.audio** | 4.2.0, 2026-12-03 | MIT code; its pretrained models are *gated* on Hugging Face (accept terms + token) | Diarization of several speakers | **Not adopted.** One owner, and SpeechBrain already verifies you. Only needed for multi-speaker meeting transcripts. |
| **SQLite (+ optional vectors)** | stdlib | public domain | Memory | **In use** (`data/memory.db`). Vector search deferred until word-overlap recall is shown to be insufficient. |

### Licence finding that needs your attention
`piper-tts` (our current neural voice engine) is **GPL-3.0-or-later**. We install it as a dependency and do not copy its code, which is fine for private use,
but if you ever distribute Vicktor, the GPL applies to how it is combined and shipped. The voice *models* carry their own licences too. This repository
has no LICENSE file yet. Kokoro (Apache-2.0) would give a GPL-free path; that is a second reason to evaluate it.

## 3. Selected dependencies and licences (runtime)

| Package | Licence | Role |
|---|---|---|
| sounddevice | MIT | audio I/O (PortAudio) |
| faster-whisper / ctranslate2 | MIT / MIT | local STT |
| openwakeword | Apache-2.0 | Silero VAD helper only |
| speechbrain | Apache-2.0 | speaker verification |
| torch / torchaudio | Apache-2.0-family / BSD | SpeechBrain runtime |
| piper-tts | **GPL-3.0-or-later** | local neural TTS |
| numpy | BSD-3-Clause (+ bundled permissive) | arrays |
| fastapi / uvicorn / httpx | MIT / BSD-3 / BSD-3 | local dashboard API |
| cryptography | Apache-2.0 OR BSD-3 | encrypted voice profile |
| psutil / soundfile / pyyaml | BSD-3 / BSD-3 / MIT | system stats, wav, config |
| anthropic | Apache-2.0 | optional API brain (unused with your subscription; no API credits are bought) |

## 4. Provider switching (documented procedure)
1. **See what is active:** the dashboard's *Privacy & usage* and *Audio devices* cards, or `data/usage.json`.
2. **STT chain:** edit `providers.stt` in `config/voice_settings.yaml`, e.g. `[faster-whisper]`. The first is primary; later ones run only if it raises.
   An unknown name stops startup with a clear error; a cloud provider is *never built* unless `providers.allow_cloud: true`.
3. **Add a provider:** write a class with `transcribe(audio) -> Transcript`, register it in `STT_PROVIDERS` in `backend/voice/providers.py` with its licence and
   `cloud=True/False`, add its name to the config, add a test like `tests/test_providers.py`.
4. **Limits:** `providers.limits.<name>: N` caps requests per day (0 = unlimited). Claude is counted as `claude`; at the cap the assistant says so out loud and keeps doing local commands.
5. **TTS:** a persona's `voice` is `piper:<model>` or a macOS voice name; the fallback voice is used when the Piper model is missing. New engines plug in at `backend/voice/text_to_speech.py::synth`.
6. **Undo:** revert the config line; nothing else changes. Restart the assistant to apply.

## 5. Measured results (this Mac, 2026-12-16)
Real hardware (`scripts/audio_check.py --latency`): microphone capture works on the EMEET; the chime was audible to the mic through the LG monitor speakers
and the Mac mini speakers; the EMEET's own speaker was not picked up by its own mic (its echo cancellation), so its audibility is *not* verified by this method.
First sound from text, per speaker: p50 ≈ 0.50–0.52 s, p95 ≈ 0.51–0.56 s (n = 6 each).

End-to-end (`scripts/convo_bench.py`, real Whisper → real Claude → real Piper, 12 turns, a synthetic "you"):

| Run | median total | worst | stt median | Claude-to-first-sentence median |
|---|---|---|---|---|
| With the conversation layer and style prompt | 1.99 s | 4.25 s | 0.33 s | 1.58 s |
| A/B: both removed (`--lean`) | 1.99 s | 3.72 s | 0.44 s | 1.86 s |

Same median with and without the new layer, so it adds no measurable delay (its own CPU cost is ≈0.015 ms p50 / 0.03 ms p99 per turn). Add ≈0.45 s end-of-speech wait in real use.
Local commands ("what time is it", greetings, switching voices): 0.36–0.57 s, **inside the 1.5 s target**. Anything that needs Claude: median ≈ 2.4–3 s, worst ≈ 4 s, **outside the target**;
the delay is Claude's own time to first words (about 1–3.8 s), which no local component can shorten. A filler ("One moment") covers it after 1.8 s.
An earlier run measured median 1.56 s on the same script, so day-to-day variance from Claude/network is about ±0.4 s.

### 5b. Candidate models, measured on this Mac (2026-12-16, synthetic speech: clarity and speed only, not how it sounds to a person)

Reproduce with `scripts/eval_audio_models.py [kokoro|smartturn]`. Listen yourself: samples are written to `data/eval/`.

| Voice | Synthesis per sentence (p50 / worst) | Real-time factor | Word errors, clean | Word errors, 10 dB noise |
|---|---|---|---|---|
| Piper alan (current) | 105 / 129 ms | 0.02 | 7.1% | 7.4% |
| Kokoro bm_george | 668 / 791 ms | 0.12 | 4.9% | 8.8% |
| Kokoro bm_lewis | 580 / 874 ms | 0.13 | 4.0% | 13.6% |
| Kokoro bm_fable | 540 / 943 ms | 0.12 | 4.0% | 9.6% |

Kokoro is 2-3 points clearer on clean speech but takes 5-6x longer before the first sound and loses its edge under noise, so it does not
earn a place against the 1.5 s target. It stays available as a GPL-free fallback if Piper's licence ever matters.

Smart Turn v3.2 (8.7 MB): 54% correct on 12 finished and 12 unfinished sentences, against 83% for the current transcript rules; it called almost
every clip "finished". It costs about 13 ms per check, so speed is not the problem; it needs real recordings with natural trailing-off to
judge fairly, which synthetic speech cannot give. Not adopted.

## 6. Implementation plan and status
| Stage | Status |
|---|---|
| Provider layer: ordered STT fallback, cloud gating, usage counts, daily caps, privacy card | **Done, tested** (`tests/test_providers.py`) |
| Device-independent audio, failover, hot-plug, text fallback | **Done** (previous stage) |
| Streaming STT → Claude → incremental TTS, barge-in, correction handling | **Done** |
| Smart Turn evaluation: compare end-of-turn decisions against the current silence + rules on recorded speech | **Done (not adopted):** 54% vs 83%, 13 ms per check; model kept in `data/models/smart-turn/` (8.7 MB) |
| Kokoro evaluation: clarity (Whisper round-trip), first-audio time and licence vs Piper | **Done (not adopted):** see section 5; model kept in `data/models/kokoro/` (114 MB int8 + 28 MB voices) |
| Secondary STT provider (sherpa-onnx or whisper.cpp) | After the two above, if a failure of faster-whisper is ever observed |
| Maintained Silero VAD package instead of openWakeWord's copy | Low-risk follow-up |
| Custom "Vicktor" wake-word model | Follow-up; needs training data |

## 7. Not complete, or would need paid services
- **Claude** is the one paid dependency: your subscription via Claude Code. No API credits are used or bought; if you ever want the API brain, that is a billing decision for you.
- **Kannada**: Claude and the macOS Kannada voice work; local Kannada *recognition* is weak (the multilingual Whisper models tried were unreliable or too slow). Not fixed.
- **No hosted STT/TTS** is implemented, on purpose. The framework (`allow_cloud`, counts, caps, banner) is ready if you ever want one.
- Untested here for lack of hardware: Bluetooth, wired mic/headset, physically unplugging the EMEET mid-sentence.
