"""The capability registry: what Vicktor and Doom can really do right now, checked, not claimed.

Every capability has a probe that actually checks its dependency, and a declared ceiling (available, experimental, planned or
unavailable). A capability is reported "available" or "experimental" only if its probe passes now; the time of the last pass is kept
(`last_successful_test`). "Planned" and "unavailable" are never promoted by a probe. Nothing here is a self-assessment of quality:
measurements are only shown when a real source supplies them."""
from __future__ import annotations

import importlib.util
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
LEVELS = ("available", "experimental", "planned", "unavailable")
Probe = Callable[[], Tuple[bool, str]]


def has_module(name: str) -> Probe:
    return lambda: (importlib.util.find_spec(name) is not None, f"python package {name} not installed")


def has_binary(name: str) -> Probe:
    return lambda: (shutil.which(name) is not None, f"{name} not found")


def has_path(p: Path, what: str) -> Probe:
    return lambda: (Path(p).exists(), f"{what} missing")


def always() -> Tuple[bool, str]:
    return True, ""


@dataclass
class Capability:
    key: str
    name: str
    description: str
    implementation: str
    ceiling: str                                   # the most this capability may be called
    probe: Probe = always
    dependencies: Tuple[str, ...] = ()
    limitations: str = ""
    improvements: str = ""


@dataclass
class CapStatus:
    cap: Capability
    status: str
    reason: str = ""
    last_ok: str = ""
    measurement: str = ""

    def line(self) -> str:
        tail = f" ({self.reason})" if self.reason and self.status != "available" else ""
        return f"{self.cap.name}{tail}"


def default_capabilities(root: Path = ROOT, config: Optional[dict] = None, extra: Optional[Dict[str, Probe]] = None) -> List[Capability]:
    extra = extra or {}
    P = lambda k, fallback=always: extra.get(k, fallback)            # noqa: E731  (live probes injected by the running assistant)
    return [
        Capability("stt_en", "English speech recognition", "Turns your speech into text on this Mac.", "faster-whisper (base.en) with a second opinion from small.en on the GPU",
                   "available", has_module("faster_whisper"), ("faster-whisper",), "English-only models. Quiet or distant speech is often marked unsure.",
                   "Normalise quiet audio before recognition; measure word error rate on real recordings."),
        Capability("stt_kn", "Kannada and Kannada-English recognition", "Would understand Kannada speech.", "none: the installed models (base.en, small.en) are English-only",
                   "unavailable", limitations="The models I use are English-only. A multilingual model has to be added and tested on real recordings first.",
                   improvements="Evaluate a multilingual Whisper model against recordings of you."),
        Capability("wake", "Called by name", "Responds only after 'Hello Vicktor' or 'Hello Doom', and goes quiet on 'stop'.", "strict activation in backend/voice/assistant.py",
                   "available", limitations="Depends on the transcript: a misheard name is missed."),
        Capability("voice_id", "Owner voice check", "Checks that a voice matches yours before acting.", "SpeechBrain ECAPA embeddings (threshold 0.40)",
                   "experimental", P("voice_id", has_module("speechbrain")), ("speechbrain",),
                   "A match is not proof of identity, and scores for your own voice overlap the borderline range on this mic. Never used alone for risky actions.",
                   "Re-enrol on the EMEET at the usual distance."),
        Capability("brain_claude", "Claude as the brain", "Answers and reasons through your Claude subscription.", "the warm `claude -p` process",
                   "available", P("claude", has_binary("claude")), ("claude CLI",), "Subject to your plan's allowance."),
        Capability("brain_local", "Local backup brain", "Keeps answering locally when Claude is unavailable.", "Ollama with a small local model",
                   "available", P("ollama"), ("Ollama",), "A 2B model: shorter, less accurate answers."),
        Capability("tts", "Speaking", "Speaks replies sentence by sentence, with a separate voice for Vicktor and Doom.", "Piper neural voices, macOS voices as fallback",
                   "available", has_path(root / "data" / "models" / "piper", "the voice files")),
        Capability("memory", "Built-in memory", "Saves notes, ideas and decisions you ask it to remember.", "SQLite store", "available",
                   limitations="Saves on an explicit 'remember' only."),
        Capability("profile", "Learning your preferences", "Learns what you tell it about yourself ('my favourite editor is X', 'call me X', 'I prefer short answers'), "
                   "revises it when you correct it, keeps the earlier answer as history, and forgets it on request.", "SQLite store with confidence, source and history", "available",
                   limitations="Explicit statements only: nothing is inferred. Only your verified voice or typed input counts. Facts extracted by long-term memory are not covered."),
        Capability("memory_long", "Long-term memory (Hindsight)", "Picks up facts from what you say and recalls them later.", "Hindsight server on this Mac, local model",
                   "experimental", P("hindsight"), ("Hindsight server",), "A 2B model extracts facts: some are missed. Whether a correction replaces the old fact is unverified."),
        Capability("files", "Finding your files", "Finds files in approved folders by name and content; opens or reveals them.", "macOS Spotlight", "available",
                   has_binary("mdfind"), ("Spotlight",), "Only the approved folders. Scripts are revealed, never run."),
        Capability("mac", "Controlling the Mac", "Opens and closes apps, volume, screenshots, windows, notes, and similar.", "AppleScript and allow-listed commands",
                   "available", has_binary("osascript"), ("osascript",), "Protected apps and risky actions need confirmation or are refused."),
        Capability("code_agent", "Coding tasks through Claude Code", "Runs approved coding tasks in your projects.", "Claude Code with a tool allow-list", "available", P("claude", has_binary("claude")),
                   limitations="No shell, no network and no pushing."),
        Capability("dashboard", "The console", "A live view of the conversation, orb, devices and status.", "React app served from this Mac",
                   "available", has_path(root / "apps" / "dashboard" / "dist" / "index.html", "the built console")),
        Capability("emergency_stop", "Emergency stop", "Stops speech, replies and a running task.", "voice phrase, button and key", "available"),
        Capability("boundaries", "Locked policy file", "Pins the boundaries so nothing, including me, can loosen them.", "a read-only policy file with a pinned hash",
                   "available", P("boundaries"), ("the policy file",),
                   "You have to create it by hand (docs/BOUNDARIES.md). Until then the built-in payment block and host allow-list still apply, but self-improvement stays off. There is no separate OS user yet."),
        Capability("self_improve", "Improving its own code", "Makes small code changes in a separate copy, tests them, and merges only if they pass.",
                   "backend/automation/self_improver.py", "experimental", P("self_improve"), ("boundaries",),
                   "Small changes only. Safety-critical files wait for your approval. No measured before-and-after yet."),
        Capability("mood", "Mood hints", "A tentative guess at your mood from words and voice.", "simple signals, confidence capped", "experimental",
                   limitations="An estimate, never a diagnosis."),
        Capability("email", "Gmail", "Would read your email.", "none", "planned"),
        Capability("github_ops", "GitHub actions", "Would work on a GitHub repository.", "none", "planned"),
        Capability("social", "Social media", "Would act on social media.", "none", "planned"),
        Capability("model_routing", "Choosing a model per task", "Would pick the best model for each task from measured results.", "none", "planned"),
        Capability("scheduler", "Background improvement scheduler", "Would review failures when idle.", "none", "planned"),
        Capability("design_critic", "Design review of its own interface", "Would measure and critique the console.", "none", "planned"),
    ]


class Registry:
    def __init__(self, capabilities: List[Capability], state_file: Path, clock: Callable[[], float] = time.time,
                 measurements: Optional[Callable[[], Dict[str, str]]] = None, settings: Optional[Callable[[], str]] = None):
        self.caps = capabilities
        self.settings = settings or (lambda: "")
        self.state_file = Path(state_file)
        self.clock = clock
        self.measurements = measurements or (lambda: {})

    def _load(self) -> Dict[str, str]:
        try:
            return json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return {}

    def evaluate(self) -> List[CapStatus]:
        last, out, changed = self._load(), [], False
        meas = {}
        try:
            meas = self.measurements() or {}
        except Exception:                                            # noqa: BLE001
            meas = {}
        for c in self.caps:
            if c.ceiling in ("planned", "unavailable"):
                out.append(CapStatus(c, c.ceiling, c.limitations or ("not built yet" if c.ceiling == "planned" else ""), "", meas.get(c.key, "")))
                continue
            try:
                ok, why = c.probe()
            except Exception as e:                                   # noqa: BLE001  (a probe that crashes is a failed probe)
                ok, why = False, f"check failed ({type(e).__name__})"
            if ok:
                last[c.key] = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.clock()))
                changed = True
            out.append(CapStatus(c, c.ceiling if ok else "unavailable", "" if ok else why, last.get(c.key, ""), meas.get(c.key, "")))
        if changed:
            try:
                self.state_file.parent.mkdir(parents=True, exist_ok=True)
                self.state_file.write_text(json.dumps(last, indent=1))
            except OSError:
                pass
        return out

    # -- what is said and shown ---------------------------------------------------------------------------
    def summary(self) -> str:
        st = self.evaluate()
        by = {lv: [s for s in st if s.status == lv] for lv in LEVELS}
        names = lambda xs, n=6: ", ".join(s.cap.name.lower() for s in xs[:n]) + (f" and {len(xs) - n} more" if len(xs) > n else "")   # noqa: E731
        parts = [f"I can reliably do {len(by['available'])} things, including {names(by['available'], 5)}."]
        if by["experimental"]:
            parts.append(f"Still experimental: {names(by['experimental'])}.")
        if by["unavailable"]:
            parts.append(f"Not working right now: {names(by['unavailable'])}.")
        if by["planned"]:
            parts.append(f"Not built yet: {names(by['planned'])}.")
        return " ".join(parts)

    def limitations(self) -> str:
        st = self.evaluate()
        lines = [s for s in st if s.status != "available"]
        head = "These are my limits right now."
        spoken = " ".join(f"{s.cap.name}: {s.status}." for s in lines[:4])
        rest = "\n".join(f"- {s.cap.name} ({s.status}): {s.cap.limitations or s.reason}" for s in lines)
        return head + " " + spoken + ("\n" + rest if rest else "")

    def detail(self, key_or_name: str) -> Optional[CapStatus]:
        k = key_or_name.lower().strip()
        return next((s for s in self.evaluate() if k in (s.cap.key, s.cap.name.lower()) or k in s.cap.name.lower()), None)

    def prompt_block(self) -> str:
        """A short, stable note for the model so it neither denies what works nor claims what does not."""
        st = self.evaluate()
        yes = ", ".join(s.cap.name.lower() for s in st if s.status == "available")
        no = ", ".join(s.cap.name.lower() for s in st if s.status in ("unavailable", "planned"))
        return (f" Facts about your own abilities (checked by the program; trust them over guesses): you really can: {yes}. "
                f"You cannot: {no}. If asked about something not listed, say you are not sure instead of claiming it."
                + (f" Your current settings, read live from the program (quote these exactly; you CAN see them): {self.settings()}" if self.settings() else ""))
