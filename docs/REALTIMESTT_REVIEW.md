# RealtimeSTT review (read-only, 2026-12-19)

Source read: `KoljaB/RealtimeSTT` (Apache-2.0, active, last push 2026-12-18): README, `core/recording.py`,
`core/realtime_boundary_detector.py`, file list. Nothing from it was installed, run or copied.

## What it is
A Python speech-to-text library: faster-whisper by default, VAD (WebRTC + Silero), wake word (openWakeWord/Porcupine),
a live "preview" transcript while you speak, and a final transcript at the pause. Its 1.2.0 fast paths (live-flush,
tail-anchored preview, Nemotron/Parakeet) are **CPU, tested on Linux x86-64 only**; on macOS the README points back to
faster-whisper. So there is no proven Apple Silicon gain from adopting it wholesale.

## Why it was not installed
It would replace Vicktor's recorder, which already does the same jobs and is wired into speaker verification,
confirmations, barge-in and the dashboard. A swap would be a rewrite of working code with no measured win on this Mac.

## Feature by feature
| RealtimeSTT idea | Vicktor today | Status |
|---|---|---|
| Silero VAD | `backend/voice/vad.py` (Silero, 450 ms pre-roll, 3-frame start) | have |
| Pre-roll so the first word is not clipped | `preroll_ms: 450`, tested | have |
| Pause = turn ends, configurable | `end_silence_ms: 380` | have |
| Longer wait when the sentence sounds unfinished | `incomplete_wait_s: 2.5`, `TRAILING` words, `_hold_fragment`, merge with the next clip | have |
| Never act on an unfinished sentence | `cl.incomplete` is held, never executed | have |
| Wake word | name match on the transcript, plus voice gate | have (different method) |
| Fast model first, accurate model for the final | base.en then small.en second opinion (now on the GPU via MLX) | have |
| Reject silence / noise transcripts | `validate()`: no-speech prob, logprob, repetition loops | have |
| Two-stage VAD (WebRTC then Silero) | Silero only | **gap**, small expected gain |
| Early transcription at the start of a pause, dropped if you resume | not done | **gap**, would hide up to ~0.3 s |
| Live partial transcript on screen | not done | **gap** (partials must never trigger actions) |
| Kannada / mixed speech | optional multilingual `small`, loaded on demand | partial, **not measured** |

## Hearing problems and their actual causes (from this machine's logs and clips)
1. **TV / video in the room.** Most "heard" lines in the log are TV dialogue. The voice gate rejects them (scores
   0.0-0.16 vs ~0.5 for you). This is room audio, not a recogniser bug.
2. **Far-field confidence is low.** Real EMEET clips score 0.3-0.6, so the old 0.72 second-opinion threshold fired on
   nearly every turn (+0.9 s). Fixed: threshold 0.5, second opinion on the GPU.
3. **Mixed voice + TV drops your own wake phrase.** "Victor, are you there?" scored 0.16 with TV under it and was
   ignored. Not changed: loosening the gate would let TV wake it.

## Not tested (no valid evidence yet)
Accuracy numbers need a quiet room and you speaking the reference sentences. The only recorded runs are dominated by TV,
so no WER, wake-word false-accept/false-reject rate, Kannada CER or false-activations-per-hour figure exists. None is
claimed. `scripts/accuracy_test.py` records and scores 20 clips once the room is quiet.
