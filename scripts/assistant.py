#!/usr/bin/env python3
"""Vicktor Phase 3: talk to it. Say 'Vicktor, what time is it?'  Ctrl+C to quit."""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.util import safe_subprocess  # noqa: E402

safe_subprocess.install()      # no fork(): avoids the libomp/PyTorch atfork crash on macOS
from backend.intelligence.response_generator import Responder, load_env  # noqa: E402
from backend.automation.agent_runner import AgentRunner  # noqa: E402
from backend.automation.self_improver import SelfImprover  # noqa: E402
from backend.intelligence.training import TrainingStore  # noqa: E402
from backend.memory.store import MemoryStore  # noqa: E402
from backend.api.metrics import Metrics  # noqa: E402
from backend.automation.mac_controller import MacController  # noqa: E402
from backend.security.audit_logger import AuditLog  # noqa: E402
from backend.policy import gateway  # noqa: E402
from backend.policy.monitor import BoundaryMonitor  # noqa: E402
from backend.system.capabilities import Registry, default_capabilities  # noqa: E402
from backend.system.telemetry import Telemetry  # noqa: E402
from backend.memory.profile import OwnerProfile  # noqa: E402
from backend.system.backlog import Backlog  # noqa: E402
from backend.system.detector import Detector  # noqa: E402
from backend.system.insights import Insights  # noqa: E402
from backend.system.research import Researcher  # noqa: E402
from backend.system.evolution import EvolutionLog  # noqa: E402
from backend.system.daie_state import DaieSettings, Usage  # noqa: E402
from backend.system.development import Developer  # noqa: E402
from backend.system.evaluation import Evaluator  # noqa: E402
from backend.system.deployment import Deployer  # noqa: E402
from backend.system.adaptation import Adapter  # noqa: E402
from backend.system.scheduler import Job, Scheduler  # noqa: E402
from backend.policy.safemode import BootGuard, KillSwitch  # noqa: E402
from backend.voice.assistant import Assistant  # noqa: E402
from backend.voice.audio_manager import AudioManager  # noqa: E402
from backend.security.secrets_manager import get_fernet  # noqa: E402
from backend.voice.speaker_identity import ProfileStore, SpeakerEncoder, SpeakerVerifier  # noqa: E402
from backend.voice.providers import UsageTracker, build_stt, privacy_summary  # noqa: E402
from backend.voice.text_to_speech import Speaker  # noqa: E402
from backend.voice.vad import SileroVAD  # noqa: E402
from backend.intelligence.personas import PERSONAS  # noqa: E402
from backend.api.events import EventBus  # noqa: E402
from backend.api.token import load_or_create  # noqa: E402
from backend.api.server import create_app, serve, start_system_monitor  # noqa: E402
from backend.voice.wake_word import match_persona  # noqa: E402


def auto_improve_loop(asst, mac, training, cfg) -> None:
    """Gradual self-improvement: when you have reported enough problems, and you have been quiet for a while, the
    agent works on them by itself (in a separate branch, tests must pass, risky files wait for your approval)."""
    need = int(cfg.get("auto_improve_min_feedback", 3))
    every = float(cfg.get("auto_improve_every_h", 24)) * 3600
    idle = float(cfg.get("auto_improve_idle_min", 10)) * 60
    while True:
        time.sleep(300)
        try:
            quiet = asst.clock() > asst.active_until + idle and not asst._inflight
            if (quiet and len(training.pending_feedback()) >= need and time.time() - training.last_auto_run() > every
                    and not mac.improver.busy):
                training.note_auto_run()
                asst.log("[auto-improve] working on the problems you reported")
                mac.do_self_improve("")
        except Exception:
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="base.en", help="Whisper model")
    p.add_argument("--barge-in", action="store_true", help="let speech interrupt Vicktor")
    p.add_argument("--local", action="store_true", help="never use Claude: a small model on this Mac answers (nothing is sent anywhere)")
    p.add_argument("--no-automation", action="store_true", help="conversation only; no Mac control")
    p.add_argument("--no-voice-gate", action="store_true", help="skip speaker verification")
    p.add_argument("--no-ui", action="store_true", help="do not start the dashboard server")
    p.add_argument("--ui-port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="open the dashboard in your browser")
    a = p.parse_args()
    if a.local:
        os.environ["VICKTOR_LOCAL_ONLY"] = "1"      # read by every place that could start Claude
    load_env()
    boundary = BoundaryMonitor(Path(__file__).resolve().parents[1], audit=AuditLog(), profile=Path(__file__).resolve().parents[1] / "data" / "browser-profile")
    boundary.start()                      # policy file + credential audit now and every hour; fails closed
    print("Boundaries:", "policy verified, self-improvement allowed" if boundary.daie_enabled else "SAFE MODE - " + boundary.reason)
    am = AudioManager()
    if a.barge_in:
        am.config["barge_in"] = True
    start = am.config.get("default_persona", "vicktor")
    training = TrainingStore()
    memory, metrics = MemoryStore(), Metrics()
    telemetry = Telemetry(Path(__file__).resolve().parents[1] / "data" / "telemetry.db")
    telemetry.import_history(Path(__file__).resolve().parents[1] / "data" / "history.jsonl")      # once: real earlier sessions become evidence
    profile = OwnerProfile()
    metrics.sink = telemetry.record_latency
    metrics.event_sink = telemetry.record_signal               # every timed stage is kept across sessions
    backlog = Backlog(Path(__file__).resolve().parents[1] / "data" / "backlog.json")
    evolution = EvolutionLog()
    daie_settings = DaieSettings()
    daie_usage = Usage(settings=daie_settings)
    researcher = Researcher(backlog, Path(__file__).resolve().parents[1], evolution=evolution, usage=daie_usage, settings=daie_settings)
    insights = Insights(telemetry, backlog, Detector(telemetry, backlog, memory=memory, profile=profile))
    guard, kill = BootGuard(), KillSwitch()
    safe_mode = guard.begin()                          # three starts in a row that never got healthy means safe mode
    if safe_mode:
        print("SAFE MODE: the last starts did not complete, so self-improvement is off. Fix the cause, then run scripts/daie.py safe-clear.")
    threading.Timer(60.0, guard.healthy).start()       # a start that ran a minute is a healthy start

    def improve_gate():
        if safe_mode:
            return False, "I'm in safe mode after repeated failed starts."
        if kill.is_on():
            return False, "The kill switch is on: " + kill.reason()
        return boundary.daie_enabled, boundary.reason
    improver = SelfImprover(enabled=improve_gate)
    root_ = Path(__file__).resolve().parents[1]
    evaluator = Evaluator(root_, root_ / "data" / "eval")
    developer = Developer(researcher, improver, evaluator, backlog, evolution, daie_usage, daie_settings)
    deployer = Deployer(improver, evaluator, backlog, evolution, root_ / "data" / "deploy_state.json")
    adapter = Adapter(telemetry, daie_settings, evolution, root_ / "data" / "adaptations.json",
                      defaults={"merge_window_s": float(am.config.get("merge_window_s", 2.0))})
    if not safe_mode:                                   # safe mode runs the config file as written, with no tuned values
        am.config.update(adapter.overlay())
    for line in adapter.review():                       # did the last adjustment help? undo it if it made things worse
        print("ADJUSTMENT REVIEW:", line)
    st_ = daie_settings

    def _research_idle() -> str:
        for i in backlog.open_issues():
            if not researcher.for_issue(i.id):
                return f"wrote {researcher.plan(i.id).id} for {i.id}"
        return ""

    def _develop_idle() -> str:
        for i in backlog.open_issues():
            if researcher.for_issue(i.id):
                return developer.develop(i.id, user_initiated=False).message
        return ""

    def _nightly() -> str:
        prev = evaluator.load("nightly")
        now = evaluator.run(root_, "nightly")
        return "nightly check: " + (Evaluator.compare(prev, now).kind if prev else "first measurement saved")

    def _digest() -> str:
        return f"wrote {scheduler.write_digest().name}"
    jobs = [Job("detect", lambda: f"{len(insights.d.run(time.time() - 86400))} issue(s) rechecked", 1800),
            Job("adjustment_review", lambda: "; ".join(adapter.review()), 3600),
            Job("adjust", lambda: adapter.apply(user_initiated=False) if adapter.propose() else "", 3600,
                lambda: (st_.get("level") >= 2 and bool(st_.get("auto_adapt")), "needs level 2 and auto_adapt")),
            Job("research", _research_idle, 3600, lambda: (st_.get("level") >= 2 and daie_usage.allow("research"), "needs level 2 and allowance")),
            Job("develop", _develop_idle, 86400, lambda: (st_.get("level") >= 3 and bool(st_.get("auto_develop")) and daie_usage.allow("develop"), "needs level 3, auto_develop and allowance")),
            Job("nightly_check", _nightly, 86400),
            Job("digest", _digest, 86400)]
    scheduler = Scheduler(daie_settings, kill, lambda: safe_mode, lambda: (boundary.daie_enabled, boundary.reason), jobs, evolution,
                          root_ / "data" / "scheduler.json", root_ / "data" / "digests",
                          busy=lambda: bool(developer.busy or improver.busy or deployer.busy),
                          views={"usage": daie_usage.summary,
                                 "backlog": lambda: {s: sum(1 for i in backlog.open_issues() if i.severity == s) for s in ("critical", "high", "medium", "low", "info")},
                                 "waiting_upgrade": improver.pending, "adjustments": adapter.history})
    hs_url = str(am.config.get("hindsight_url") or "")
    if hs_url:                                       # Hindsight on top of the old store; the old store stays the fallback
        from backend.memory.hindsight_memory import HindsightMemory
        memory = HindsightMemory(memory, hs_url, bank=str(am.config.get("hindsight_bank", "vicktor")), metrics=metrics)
        print(f"Memory: Hindsight at {hs_url} (falls back to the built-in memory if it is not running)")
    root_dir = Path(__file__).resolve().parents[1]
    live = {"backup_ok": False}

    def _hindsight_up():
        try:
            return gateway.get(hs_url.rstrip("/") + "/health", timeout=0.6).status_code == 200, "the Hindsight server isn't running"
        except Exception:                                                                            # noqa: BLE001
            return False, "the Hindsight server isn't running"

    def _measure():
        st = metrics.summary()["stages"]
        out = {}
        if st.get("stt"):
            out["stt_en"] = f"recognition median {st['stt']['p50']} s over {st['stt']['n']} utterances"
        if st.get("claude_first"):
            out["brain_claude"] = f"first words median {st['claude_first']['p50']} s, slowest 5% {st['claude_first']['p95']} s"
        if st.get("first_audio"):
            out["tts"] = f"first sound median {st['first_audio']['p50']} s over {st['first_audio']['n']} replies"
        return out
    def _live_settings() -> str:
        merge = adapter.current("merge_window_s")
        return (f"end-of-speech pause {int(am.config.get('end_silence_ms', 700))} ms (how long silence must last before a sentence counts as finished); "
                f"unfinished-sentence wait {merge} s (extra time given when a sentence sounds unfinished, so it can be joined with the next piece); "
                f"talk-over (interrupting a reply by speaking) {'on' if am.config.get('barge_in', 'auto') in ('auto', True) else 'off'}; "
                f"voice-match threshold {am.config.get('speaker_threshold', 0.4)}; Doom answers in one or two sentences unless asked for detail. "
                "To change the pauses, the owner edits config/voice_settings.yaml (end_silence_ms, merge_window_s) and restarts, or says 'what would you adjust'.")
    registry = Registry(default_capabilities(root_dir, am.config, extra={
        "ollama": lambda: (live["backup_ok"], "Ollama or its model isn't running"),
        "hindsight": _hindsight_up if hs_url else (lambda: (False, "not configured")),
        "boundaries": lambda: (boundary.state.ok, boundary.reason or "policy not verified"),
        "self_improve": lambda: (boundary.daie_enabled, boundary.reason),
        "voice_id": lambda: (__import__("importlib").util.find_spec("speechbrain") is not None and any((root_dir / "data" / "profiles").glob("*.vprof")), "no voice profile enrolled"),
    }), root_dir / "data" / "capabilities.json", measurements=_measure, settings=_live_settings)
    resp = Responder(am.config.get("claude_model", "claude-haiku-5-5"), persona=start, self_knowledge=registry.prompt_block,
                     persona_models={"doom": am.config["doom_model"]} if am.config.get("doom_model") else None,
                     address_as=am.config.get("address_as"), address_every=int(am.config.get("address_every", 10)), brain="local" if a.local else am.config.get("brain", "auto"),
                     persistent=bool(am.config.get("claude_persistent", True)), training=training)
    resp.warm()                            # start a warm Claude process per voice while the models load
    if a.local or am.config.get("backup_brain", "ollama") != "off":
        ok = resp.use_backup(model=am.config.get("backup_model", "qwen3.5:2b"))
        live["backup_ok"] = bool(ok)
        if a.local:
            print("LOCAL MODE: Claude is switched off. " + ("Answers come from the model on this Mac." if resp.use_local_brain() else
                  "The local model is not available, so only built-in commands and simple answers work (is Ollama running?)."))
        print(f"Backup brain (when Claude's allowance runs out): {'local ' + resp.backup_name if ok else 'not available (is Ollama running with ' + resp.backup_name + '?)'}")
    if am.input_device() is None:
        def _waiting(t):
            if t == 0 or int(t) % 20 == 0:
                print("No microphone found. Plug in the EMEET (or any mic) and I'll start by myself. Ctrl-C to quit.", flush=True)
        try:
            am.wait_for_input(on_wait=_waiting)
        except KeyboardInterrupt:
            return
        print("Microphone found.", flush=True)
    mic, spk = am.input_device(), am.output_device()
    print(f"Mic: {mic.name} | Speaker: {spk.name if spk else 'none (text only)'} | "
          f"Brain: {resp.brain_name if resp.client is not None else 'local rules only (log in to Claude Code or set ANTHROPIC_API_KEY)'}")
    root = Path(__file__).resolve().parents[1]
    from backend.automation.reminders import ReminderScheduler, ReminderStore
    reminders = ReminderStore(root / "data" / "reminders.db")
    search_dirs = [Path(d).expanduser() for d in (am.config.get("file_search_dirs") or [])]
    mac = MacController(search_dirs=search_dirs, projects={"vicktor": str(root), **(am.config.get("projects") or {})}, agent=AgentRunner(),
                        improver=improver, developer=developer, deployer=deployer, adapter=adapter, scheduler=scheduler, kill=kill, daie_settings=daie_settings, capabilities=registry, insights=insights, profile=profile, researcher=researcher, evolution=evolution, training=training, reminders=reminders, exchange=lambda: resp.history[-2:], memory=memory)
    speaker = Speaker(am)
    speaker.set_persona(PERSONAS[start])
    speaker.warm(PERSONAS.values())        # pre-load both voices: switching Vicktor <-> Doom is instant
    speaker.set_persona(PERSONAS[start])
    verifier = None
    prof = ProfileStore(get_fernet()).load(am.config.get("speaker_profile", "owner"))
    if prof and am.config.get("speaker_gate", True) and not a.no_voice_gate:
        verifier = SpeakerVerifier(SpeakerEncoder(), [prof], float(am.config.get("speaker_threshold", 0.45)))
        print(f"Voice gate ON: only '{prof.name}' can command Vicktor.")
    else:
        print("Voice gate OFF (no enrolled profile - run scripts/enroll.py).")
    root_dir = Path(__file__).resolve().parents[1]
    bus = None if a.no_ui else EventBus(persist=root_dir / "data" / "history.jsonl")
    if bus is not None:
        telemetry.attach(bus)
    usage = UsageTracker(limits=(am.config.get("providers") or {}).get("limits"))
    stt = build_stt(am.config, a.model, usage, on_event=lambda k, w: metrics.event("error" if k == "stt_error" else "recovery", w))
    asst = Assistant(am, stt, SileroVAD(), speaker, resp, match_persona, verifier=verifier,
                     automation=None if a.no_automation else mac, audit=AuditLog(), bus=bus, memory=memory, metrics=metrics, usage=usage, profile=profile)
    if hasattr(memory, "idle_since"):
        memory.idle_since = asst.idle_for              # Hindsight remembers only while you are quiet
    if bus is not None:
        bus.subscribe(scheduler.on_event)
    scheduler.start()
    def _live_change(key, value):
        if key == "merge_window_s":
            asst.merge_s = float(value)
            threading.Thread(target=resp.warm, daemon=True).start()          # Doom's instructions carry the live value
    adapter.live = _live_change                                                  # takes effect now
    ReminderScheduler(reminders, asst.reminder_due).start()          # spoken or shown when a reminder you set comes due
    if bus is not None:
        token = load_or_create(root_dir / "data" / "ui_token")     # stable across restarts
        bus.emit("devices", value={"mic": mic.name, "speaker": spk.name if spk else None,
                                   "brain": resp.brain_name if resp.client is not None else "Local rules only",
                                   "duplex": asst.barge_in})
        bus.emit("gate", value={"enabled": verifier is not None, "profile": prof.name if prof else None,
                                "threshold": float(am.config.get("speaker_threshold", 0.45))})
        bus.emit("persona", value=start)
        bus.emit("state", value="listening" if asst.active_until > asst.clock() else "standby")
        try:
            ver = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=root_dir, timeout=3).stdout.strip() or "dev"
        except Exception:
            ver = "dev"
        bus.emit("memory", value={"count": memory.count()})
        bus.emit("audio", value=am.status())
        asst.privacy_fn = lambda: privacy_summary(am.config, resp.brain_name if resp.uses_claude else "nothing (runs on this Mac)", usage)
        bus.emit("privacy", value=asst.privacy_fn())
        serve(create_app(bus, asst, token, version=ver, memory=memory, metrics=metrics, audio=am, daie=scheduler.snapshot,
                         daie_stop=lambda: mac.do_daie_control("stop")), a.ui_port)
        start_system_monitor(bus)
        url = f"http://127.0.0.1:{a.ui_port}/?token={token}"
        print(f"Dashboard: {url}")
        if a.open:
            gateway.open_in_browser(url)
    if not asst.strict:
        asst.speaker.say(resp.phrase("ready", "Vicktor is ready."))
    if asst.strict:
        print("Standing by SILENTLY. Say 'Hello Vicktor' or 'Hello Doom' to call me; say 'stop' to silence me again.")
    else:
        print("Ready. 'Vicktor, ...' = Jarvis-style voice | 'Doom, ...' = enhanced assistant, Doom voice")
    try:
        if am.config.get("auto_improve", True) and not a.no_automation:
            threading.Thread(target=auto_improve_loop, args=(asst, mac, training, am.config), daemon=True,
                             name="auto-improve").start()
        asst.run()
    except KeyboardInterrupt:
        asst.stop()

if __name__ == "__main__":
    main()
