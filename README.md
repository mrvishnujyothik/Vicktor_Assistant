# Vicktor AI

Local-first personal voice assistant for macOS. Works with any audio device: built-in mic/speakers,
USB mics and speakerphones, Bluetooth headsets, and monitor (HDMI/DisplayPort) speakers.

## Status
- **Phase 1 — audio foundation: implemented** (device detection with transport type, independent
  input/output selection, hot-plug watch, mic/speaker/echo diagnostics).
- **Phase 2 — VAD + speech-to-text + wake word: implemented** (Silero VAD segmenter, local
  faster-whisper, fuzzy "Vicktor" matching on transcripts; live demo `scripts/listen.py`).
- **Phase 3 — speech output & conversation: implemented** (offline macOS TTS on the selected output
  device, sentence-streamed and interruptible; local instant answers; Claude for open questions when
  `ANTHROPIC_API_KEY` is set in `.env`; follow-up window; stop/cancel; optional barge-in).
- **Phase 4 — speaker enrollment & verification: implemented** (SpeechBrain ECAPA embeddings, cosine
  scoring with an "uncertain" band, encrypted profile in `data/` with the key in the macOS Keychain,
  voice gate in the assistant, delete/re-enroll). Voice match is for personalization only — sensitive
  actions will need extra confirmation in later phases.
- Phases 5–11 (wake word, STT, TTS, speaker ID, mood, Claude Code, Mac automation, memory,
  agents, dashboard, security hardening): not started.

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Usage
```bash
.venv/bin/python scripts/diagnostics.py --list      # list devices
.venv/bin/python scripts/diagnostics.py             # full diagnostics (plays a short tone)
.venv/bin/python scripts/diagnostics.py --no-tone   # silent checks only
.venv/bin/python scripts/diagnostics.py --watch     # report plug/unplug events
.venv/bin/pytest -q                                 # unit tests (no hardware needed)
```
```bash
.venv/bin/python scripts/listen.py   # say "Vicktor, open Claude Code" (downloads Whisper base.en on first run)
```
```bash
cp .env.example .env   # optional: add ANTHROPIC_API_KEY for open-ended answers
.venv/bin/python scripts/assistant.py   # "Vicktor, what time is it?" ... follow-ups need no wake word for 8 s
```
```bash
.venv/bin/python scripts/enroll.py            # record 6 phrases; saves encrypted embeddings only (no audio)
.venv/bin/python scripts/enroll.py --status   # / --delete
.venv/bin/python scripts/assistant.py         # voice gate turns on automatically once enrolled
```
**Two personas, two voices** (stylised, built from macOS voices + DSP — not clones of any actor or film):
- `Vicktor, ...` — Jarvis-style British AI butler: clean, precise, dry. Uses `claude_model` (fast).
- `Doom, ...` (or `Doctor Doom, ...`) — the *enhanced* assistant: deep armoured villain voice, bigger model
  (`claude-opus-5-5`), longer, more analytical answers, in-character wording.
Say the name to pick one, or say "switch to Doom" / "switch to Vicktor". Follow-ups keep the current voice and
the conversation context carries across switches. Preview both: `.venv/bin/python scripts/voice_demo.py`.
Doom's voice is a **neural** voice (Piper `en_GB-alan-medium`), deepened with natural-sounding pitch scaling and
a warm, dry room — none of the metallic/octave/comb effects that make a voice robotic. Download it once with
`scripts/get_piper_voice.sh` (~63 MB); without it Doom falls back to a macOS voice. A Russian-accented Doom is
still available with `accent: true` (uses a Russian macOS voice; Yuri if installed, else Milena) but is more robotic.
Tune by ear: `scripts/voice_tuner.py --variants`, then `--pick "C very deep"`, or `--apply deeper slower` (or run
it with no arguments for an interactive prompt). Choices are saved in `config/voice_tuning.yaml`.

Clarity: speech renders at 44.1 kHz; Doom is deepened with the synthesizer's own pitch control (no resampling) and
both voices get a consonant-presence lift and light compression. Check it objectively with
`scripts/voice_clarity_bench.py 6` (Whisper word-error-rate with added noise; lower = clearer).
Tune voices in `backend/intelligence/personas.py`; `default_persona`, `address_as`, `doom_model` are in the config.

Wake word note: "Vicktor" has no pretrained openWakeWord model, so Phase 2 detects it by VAD -> Whisper ->
fuzzy match (~0.3 s STT on M4). A dedicated trained model can replace this later.

macOS will ask for Microphone permission for your terminal on first run.

Devices: by default Vicktor follows whatever macOS has selected. Pin devices in
`config/voice_settings.yaml` (`input_device`, `output_device`, or a `preferred_devices` list such as
`["AirPods", "EMEET"]`). `listen.py --input "AirPods Pro"` overrides for one run. The listener re-opens
the mic automatically when you connect/disconnect a device or change the default input.

## Quality checks (run all of them)
```
.venv/bin/pytest -q tests                 # unit, integration, API attack tests, automation fuzzing
.venv/bin/python -m pyflakes backend scripts tests
.venv/bin/bandit -q -r backend scripts -ll
.venv/bin/pip-audit
(cd apps/dashboard && npm run build && npm audit --omit=dev)
```
Known limits: this Mac's system Python is 3.9, which caps `torch`, `starlette`, `urllib3`, `requests` and `python-dotenv` below
the versions that fix their published advisories (fixes need Python 3.10+). The console is bound to 127.0.0.1 and needs a token,
which limits exposure. Real-voice behaviour (barge-in over a TV, accents, distance) can only be checked on the actual room.

## Teaching it, and letting it improve itself
- **Teach by voice (or type it in the console):** "learn that I prefer short answers with Python examples", "from now on explain
  things step by step". Lessons apply to both voices immediately. "What have you learned?", "forget lesson 2",
  "forget everything you've learned". Lessons can shape how he talks, never loosen safety rules. Files: `data/training/`.
- **Report problems:** say "that was wrong", "too slow", "you misunderstood me". Each is saved with the exchange it was about.
- **Improve on request:** "improve yourself so you answer faster" (or `scripts/self_improve.py "..."`). Claude Code works in a
  separate git worktree, the whole test suite must pass (and may not shrink), the change must be small and delete nothing, then
  it is committed and merged into your branch. Nothing is ever pushed. Changes to safety-critical files (permissions, voice ID,
  API access, dependencies) wait on a branch until you say "approve the improvement". "Undo the last improvement" reverts it.
- **Gradual, by itself:** once 3 reported problems are waiting and you've been quiet for 10 minutes, it runs the same
  process on them, at most once a day (`auto_improve` in the config). Takes effect when the assistant restarts.
- **Understanding:** a doubtful transcript gets a second opinion from a bigger Whisper model, and if it is still unsure
  Claude is told to ask "Did you mean…?" instead of guessing.

## Response speed
`scripts/convo_bench.py` replays a scripted 12-turn conversation (both voices, a switch, a long run-on question) through
the real pipeline and prints where the time goes per turn. Measured on this Mac: from the end of your speech to the first
word, median 2.6 s -> 1.7 s (worst 5.2 s -> 2.7 s); local commands (time, switching voices) ~0.5 s. What changed:
a warm Claude process per voice (`claude_persistent`), replies that open with a short sentence which is spoken at once, and
the first spoken piece cut at a clause instead of waiting for a full stop. `--oneshot` shows the old behaviour.

## Strict activation (default)
Silent from launch. Only **"Hello Vicktor"** or **"Hello Doom"** (also hi/hey/ok) wakes it: nothing else is answered, not
even "Vicktor, ...". "Hello Doom, explain X" wakes Doom and answers X. Once called it keeps answering without the name
until you say a bare **"stop"** (also "stop it", "be quiet", "shut up", "enough"): that cuts off speech, cancels the
answer being prepared and any pending question, says nothing, and goes silent until the next "Hello ...". "Stop the
music" is still a music command. Finished background tasks stay silent while it is standing by. Turn off with
`strict_activation: false` in `config/voice_settings.yaml`. Typing in the dashboard counts as calling.

## Dashboard (the console)
`scripts/assistant.py` starts a local dashboard and prints `Dashboard: http://127.0.0.1:8765/?token=...` (add `--open` to
launch it). It shows the live voice orb and mic waveform, the conversation (what you said, what they answered, actions
taken, ignored voices), the current voice with a Vicktor/Doom switch, mic and speaker, voice-gate status, the running
coding task, Mac CPU/memory, and an on-screen Approve/Deny card for spoken confirmations. Buttons: mute mic, emergency
stop, and a box to type a command. Preview without a mic: `.venv/bin/python scripts/ui_demo.py`.
- Security: bound to 127.0.0.1, every call needs a random per-run token, and cross-site requests are rejected.
- Build/rebuild the UI: `scripts/build_ui.sh` (React + TypeScript + Vite; `apps/dashboard`). `--no-ui` turns it off.

## Responsiveness
- **Speaks while it thinks:** Claude answers stream in; the first sentence is spoken ~1.5 s after you stop talking, the
  next is rendered while the current one plays, and a short "One moment" covers slow answers.
- **Full duplex on the EMEET:** with the EMEET as both mic and speaker (hardware echo cancellation; measured ~0 echo vs.
  a loud echo from the Mac speakers) it keeps listening while talking and stops the moment you speak. `barge_in: auto`.
- **Long thoughts:** a pause mid-sentence is merged with the rest (`merge_window_s`), speech up to 45 s is handled in one
  go, and conversation memory is ~20 turns, shared when you switch Vicktor <-> Doom.
- **Smooth switching:** both voices are pre-loaded. "Doom, ...", "switch to Vicktor", "let me talk to Doom",
  "hand me over to Doom and explain X" all work, and the answer to X comes in the new voice.
- **Hearing:** quiet speech is levelled before recognition, Whisper is primed with your names and commands, endpointing is
  450 ms (`end_silence_ms`), and a borderline voice score is accepted mid-conversation right after you were verified.

## Voice control of your Mac (Phase 7, allowlisted)
Both assistants address you as **Master Vishnu** (`address_as` in the config) and act only on your enrolled voice.
Safe actions run at once; risky ones ask for a spoken yes/no first. There is no path from speech to an arbitrary
shell command, and every action is logged to `data/audit.log`.
- Apps: "open Safari", "close Notes" (asks first; Finder/Terminal/Claude are protected)
- Sound & screen: "volume up", "set volume to 30", "mute", "take a screenshot", "lock the screen" (asks first)
- Web & folders: "search for ...", "open github.com", "open my downloads folder"
- Files: "create a folder called X on the desktop", "take a note saying ..." (approved folders only)
- Claude Code: "open Claude Code in vicktor" (asks first; approved projects only, see `projects:` in the config)
- Claude Code agent: "ask Claude to fix the failing tests in vicktor" or just "fix the bug in the code" (asks first; works
  only inside approved projects; may read/edit files and run tests + read-only git; no commits, pushes, installs or other
  shell; reports back by voice; full result saved in `data/agent_runs/`)
- Dev: "run the tests" (asks first), "git status"
- Files & apps: "find the file called budget", "open file budget", "pause the music", "next track", "minimize the window",
  "full screen", "next tab", "type hello world" (asks first; never into a terminal)
- Info: "what's the battery", "system status"; "emergency stop" halts everything.
Run both personas at once: `scripts/enroll.py` once, then `scripts/assistant.py` ("Vicktor, ..." / "Doom, ...").


## Shared memory, voice modes, mood hints (both assistants)
- **Python 3.10+** is required (developed on 3.12): `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`.
- **Memory** (`data/memory.db`, SQLite, owner-only): "remember this idea …", "remember the decision …", "remember for the vicktor project …",
  "what do you remember about …", "correct memory 3 to …", "delete memory 3", "forget all my memories" (asks first). Vicktor and Doom read the
  same file, so what you tell one the other knows. Anything that looks like a password, key, card number or code is refused, and is
  not written to the transcript or logs either. Retrieval is keyword-scored; there is no vector database until it is needed.
- **15 voice modes**: normal, professional, developer, learning, creative, companion, fast, deep thinking, quiet, secure, kannada, listening,
  task, research, do not disturb ("switch to developer mode", "activate deep thinking", "enable quiet mode", "speak Kannada"). A mode adds
  instructions for the same Claude brain and adjusts speaking speed; *listening* only transcribes, *secure* asks before every action,
  *quiet* / *do not disturb* hold back background announcements. Also: "be more concise", "explain in detail", "speak slowly", "talk normally".
- **Mood hint**: loudness, pace, pitch movement (relative to your own average) and wording give a *tentative* hint to Claude (confidence capped
  at 60 %, usually "unclear"). What you say about how you feel always wins; "stop analysing my mood" turns it off. It is not a diagnosis.
- **Kannada**: Claude answers in Kannada script and the macOS Kannada voice (Soumya) speaks it. Speech input uses the fast English model,
  which writes Kannada phonetically in English letters that Claude reads. A multilingual Whisper is opt-in (`kannada_multilingual_stt: true`):
  in testing `small` was unreliable and `large-v3-turbo` took about 10 s per utterance on this Mac, so neither is the default.
- **Latency** (dashboard card and `/api/metrics`): measured p50/p95/p99 for speech recognition, Claude's first words and first audible sound,
  against the 1.5 s target. Local answers meet it; Claude-backed answers usually land around 1.5-2.1 s (plus ~0.45 s waiting for you to finish).
- **If Claude is unreachable** it retries once, says so out loud, keeps the conversation, shows it on the dashboard, and never answers with
  another model pretending to be Claude.

## Calling him, and understanding what you mean
- **Calling by name:** after "stop" (or at start-up) his name in your voice wakes him: "Hello Doom", "Doom, ...", "So, Doom.", "How are you, Doom?",
  "Switch to Vicktor." A name in the middle of a sentence ("tell me about the Doom game") does not. Common mishearings such as "Vista" count too.
- **Claude as interpreter:** when the built-in phrases do not match, Claude may reply with one line `ACTION: <fixed phrase>`; the system runs that
  phrase through the same allowlist, risk rules and spoken confirmations as any command (Claude can pick actions, not invent them).
  Wordings that worked are saved in `data/training/aliases.json` (owner-only) and run instantly, without Claude, next time.

## Any microphone, any speaker
- **Selection modes** (dashboard "Audio devices" card, or `audio_mode` in `config/voice_settings.yaml`): *auto* keeps whatever macOS is using and, if it
  disappears, switches to the best other device (USB, Bluetooth, monitor, built-in); *preferred* tries your saved names first; *manual* uses exactly the
  input and output you picked and never substitutes silently. Input and output are chosen independently; choices are saved in `data/audio_prefs.json`.
  No brand is hard-coded.
- **Failover:** if a speaker fails mid-sentence (unplugged, Bluetooth dropped) the sentence is replayed on the next speaker and the change is shown in the
  device history. If no speaker works, the answer still appears on the dashboard and as a macOS notification. If no microphone exists it says so
  (banner + notification) instead of pretending to listen. Conversation state is untouched by device changes; Vicktor/Doom switching never touches audio.
- **Check real hardware:** `scripts/audio_check.py [--latency]` records from every microphone, plays a chime to every speaker while a microphone listens,
  forces a real PortAudio failure to exercise failover, and times first sound per speaker. "Accepted" is not "audible": it reports both.

## Talking like a person
`backend/intelligence/conversation.py` (deterministic, tested; Claude stays the only reasoner):
- **Speech patterns:** fillers and stutters are dropped (emphasis like "really, really" kept); self-corrections ("open Chrome, no wait, Safari",
  "for Monday... actually Tuesday", "to John, sorry, I meant James") keep the final wording and tell Claude what was taken back; false starts
  ("Can you create a... actually, before that, check my project") act on the last intention and remember the abandoned one without doing it.
- **Unfinished sentences** ("Can you open...", "What if we") are never acted on: it waits, then asks "Go on, I'm listening." once. "Wait" / "hold on"
  silence it; "go ahead" / "let's continue" resume; "forget that for now" sets the topic aside and brings it back on request.
- **Interruptions:** cutting in remembers what he was saying, so "Where exactly?" means that; the dropped rest of the reply is marked in the transcript; stale
  speech never queues up; stop latency is measured (`barge_in`, `stop_call` stages).
- **Context without repetition:** each turn Claude gets a short note (topic, set-aside topics, decisions, ruled-out options, repeated preferences, what "that"
  probably refers to, the time, a temporary-device-change flag), not the whole conversation. Spoken text is cleaned of markdown, URLs and code.
- **State machine:** 18 event-driven states, interruption legal from any state; shown on the dashboard's Conversation card.

Full retest: `.venv/bin/python scripts/retest.py` (10 different ways).
See docs/SPEECH_ACCURACY.md for the speech-accuracy fixes and how to run the recording test.
