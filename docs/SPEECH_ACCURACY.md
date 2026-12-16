# Speech accuracy: root-cause report and fixes (2026-12-16)

Reported: "Hello, Vicktor" heard as "I love Vicktor"; silence turned into "More things"; the title "Master Vishnu" in every reply.

## Root causes (found by reproducing on the real EMEET microphone)

| Symptom | Root cause | Evidence |
|---|---|---|
| Words appeared out of silence | A long **priming prompt** (`Vicktor, Doom, Master Vishnu. Vicktor, open Safari. ... VAPT, API, GitHub, Claude Code.`) was given to Whisper on every clip. When the clip has no clear speech, Whisper *continues the prompt*. | 3 of 8 quiet-room clips on the real mic came back as `VAPT, API.` / `VAPT, API, GitHub Code.`; the same clips without the prompt did not. The live console showed `'VAPT, API, GitHub, Claude Code.'` as a "voice". |
| Junk got through the filter | A segment was dropped only if `no_speech_prob > 0.6` **and** `avg_logprob < -0.7` at the same time. | Invented segments measured `no_speech_prob` 0.81-0.86; real speech in the same room measured 0.04-0.12, so one condition was enough. |
| "Master Vishnu" everywhere | All 34 canned phrases hard-coded the title, and Claude was told on every request to "address the user as Master Vishnu". | Count of `{a}` in `personas.py`; the system prompt text. |
| Background audio looked like invented speech | The mic hears the room. 20 clips from the real mic at -24 to -35 dBFS were **not silence**: they were TV or people talking nearby, transcribed faithfully ("Thank you for watching", "You're gonna wanna be the one on everybody"). | `scripts/accuracy_test.py --silence 20`. |

"Hello, Vicktor" becoming "I love Vicktor" could not be reproduced with synthetic voices (all 24 variants gave "Hello, Victor/Vicktor"). It needs your real voice: see the recording test below. What changed for that case: a doubtful reading is now flagged, a second model checks it, and if the two disagree and neither is sure he asks "Did you mean...?" instead of acting.

## What changed

* **No priming prompt by default** (`stt_prompt` in config if you want one). Names are matched by sound afterwards ("Victor" counts as Vicktor), which cannot invent words. If a prompt is set, a clip made only of prompt words is rejected.
* **Acoustic validation** of every segment: no-speech probability above 0.6, very low confidence, repetition loops and punctuation-only segments are dropped; a clip with nothing left becomes an empty utterance, never words. Thresholds are in `stt_thresholds`.
* **Honest uncertainty:** confidence below 0.5, or two models disagreeing while neither is sure, marks the clip `low`; the assistant then asks instead of guessing, and Claude is told the speech recogniser was unsure.
* **Verbatim path:** the transcript Claude receives is the validated recogniser text plus a note if it was unsure. Nothing rewrites it.
* **Utterance IDs and timeline:** every utterance gets an id (`u1`, `u2`, ...) with its audio stats (length, level, peak, clipping), confidence, models-agree flag, timings, outcome (`heard`, `rejected`, `ignored`) and dropped-frame count. Nothing from an older utterance can join a new one.
* **Title policy** (`address_every`, default 10): the title is used for the first greeting after a long gap and now and then; everything else has it removed, whether it came from a canned phrase or from Claude.
* **Dashboard:** a Speech accuracy card shows the last utterance with its real values.

## Measured

| Check | Result | Status |
|---|---|---|
| Real EMEET mic, nobody speaking, 8 clips, old setting vs no prompt | words from the prompt in 3/8 with the prompt, 0/8 without | PASSED |
| Real EMEET mic, 20 clips of room sound (TV/people, -24..-35 dBFS) | became words: old setting 19/20, new pipeline 14/20, all 14 marked low-confidence | PASSED as measured; **not** a silence test (the room was not silent) |
| Synthetic digital silence, hum and white noise, 35 clips | 0/35 words in both settings | PASSED (does not separate the two settings) |
| Short-clip latency, second model always on vs only when doubtful | 1.15 s vs 0.26 s per 2 s clip | measured; second look stays off for clear clips |
| Unit tests | `tests/test_speech_accuracy.py` | PASSED |
| **"Hello, Vicktor" x20 with your voice on EMEET, Mac mic, Bluetooth, wired** | needs you speaking | **NOT TESTED** |
| Kannada and mixed Kannada-English recognition | needs real speech | **NOT TESTED** |
| Streaming/partial transcripts | the recogniser is batch, not streaming | **NOT IMPLEMENTED** |

## Run the recording test yourself

```bash
.venv/bin/python scripts/accuracy_test.py --say "Hello, Vicktor." --reps 20 --device EMEET
.venv/bin/python scripts/accuracy_test.py --silence 20 --device EMEET
.venv/bin/python scripts/accuracy_test.py --files data/accuracy/<session>      # re-score saved clips
```
Stop the assistant first (it also uses the microphone). Each clip is transcribed with the new pipeline and with an approximation of the old
one, and the report gives exact matches, word-error rate, how many were marked unsure or rejected, and p50/p95/p99 transcription time.
Recordings stay in `data/accuracy/` (git-ignored); `--purge` deletes them afterwards.
