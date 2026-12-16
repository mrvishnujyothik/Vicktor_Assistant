# Vicktor AI

Local-first personal voice assistant for Mac mini M4 + EMEET OfficeCore M1A.

## Status
- **Phase 1 — EMEET audio foundation: implemented** (device detection, input/output selection,
  hot-plug watch, mic/speaker/echo diagnostics).
- Phases 2–11 (wake word, STT, TTS, speaker ID, mood, Claude Code, Mac automation, memory,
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
macOS will ask for Microphone permission for your terminal on first run.

Configure devices in `config/voice_settings.yaml`.
