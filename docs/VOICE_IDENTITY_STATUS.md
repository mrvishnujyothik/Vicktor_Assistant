# Voice identity, noise rejection and addressee detection: status against the specification

Status words: PASSED = built and covered by tests that ran; PARTIAL = part of it exists; NOT BUILT = not started;
NOT TESTED = no real-voice or real-device result yet. Nothing here has a measured false-accept or false-reject rate,
because no recording of your voice in a quiet room has been captured yet (the two attempts caught TV dialogue).

| Area | Status | Where / what is missing |
|---|---|---|
| Enrolment from several samples, encrypted local profile, delete and re-enrol | PARTIAL | `scripts/enroll.py`, `speaker_identity.py`. No Kannada or mixed-language prompts, no noise/quality rejection of samples |
| Verification (ECAPA, SpeechBrain), separate from authentication | PASSED (code) / NOT TESTED (real error rates) | Three outcomes exist as verified / uncertain / unknown (+ too_short). Risky actions need a stronger match (0.55) and a spoken yes |
| Diarization, speaker-change and overlapping-speech detection | NOT BUILT | Whole utterances are scored, never split by speaker |
| Media/TV detection | NOT BUILT | TV is handled only indirectly: weak voice match + unsure words stays quiet; repeat and hallucination filters |
| Addressee: to him vs about him | PARTIAL | `addressee.py` ignores clear third-person mentions ("Vicktor is helping me"). Not built: talking to another person, self-talk, background conversation as separate classes |
| Wake word plus voice | PASSED (code) | Name is matched in the transcript, then the voice check; a custom acoustic wake model is not built |
| Noise suppression and echo | PARTIAL | `noise_filter.py`, EMEET hardware echo cancellation, mic gated while he speaks, barge-in. No playback-reference echo canceller, no noise-type classifier, no DeepFilterNet/RNNoise |
| Listening state machine with reasons | PARTIAL | The 18-state conversation machine exists; the 20 listening states in the specification (privacy off, other speaker, media...) do not |
| Privacy | PARTIAL | Mic mute, standby by default, nothing stored but short-lived buffers, cloud use shown on the Privacy card. No recording/meeting mode |
| Multi-device calibration | PARTIAL | Device switching and failover tested on real hardware; per-device threshold calibration not built |
| Diagnostics | PARTIAL | Per-utterance id, quality, reasons, level and dropped frames in the dashboard; no speaker-count or addressee panel |
| Real-world test matrix (35 cases) | NOT TESTED | Needs a quiet room, other speakers and the other microphones |

Next steps that would move the numbers: record your voice in a quiet room (20 clips) to measure the real match scores
and set thresholds from data; then add a second speaker's recordings to measure false accepts.
