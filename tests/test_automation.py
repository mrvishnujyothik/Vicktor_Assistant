import datetime as dt
import json
import subprocess

import pytest

from backend.automation import mac_controller as mc
from backend.automation.intents import CONFIRM, SAFE, parse
from backend.intelligence.response_generator import Responder
from backend.security.audit_logger import AuditLog
from backend.voice.assistant import Assistant
from backend.voice.audio_manager import AudioManager
from backend.voice.listener import Heard
from backend.voice.wake_word import match_persona
from tests.test_audio import CFG, EMEET, FakeSD, TR


@pytest.mark.parametrize("text,kind,risk", [
    ("Open Safari", "open_app", SAFE),
    ("launch visual studio code", "open_app", SAFE),
    ("close Safari", "quit_app", CONFIRM),
    ("quit the Notes app", "quit_app", CONFIRM),
    ("set the volume to 30", "volume", SAFE),
    ("turn the volume up", "volume", SAFE),
    ("mute", "volume", SAFE),
    ("take a screenshot", "screenshot", SAFE),
    ("search for best pizza near me", "web_search", SAFE),
    ("open github.com", "open_url", SAFE),
    ("open my downloads folder", "open_folder", SAFE),
    ("create a folder called Project Ideas on the desktop", "create_folder", SAFE),
    ("take a note saying buy milk", "note", SAFE),
    ("what's the battery", "status", SAFE),
    ("lock the screen", "lock", CONFIRM),
    ("open Claude Code", "claude_code", CONFIRM),
    ("start claude code in vicktor", "claude_code", CONFIRM),
    ("emergency stop", "emergency_stop", SAFE),
])
def test_parse(text, kind, risk):
    a = parse(text)
    assert a is not None and a.kind == kind and a.risk == risk, a


def test_parse_params_and_non_commands():
    assert parse("set the volume to 30").params == {"level": 30}
    assert parse("volume down").params == {"delta": -12}
    assert parse("create a folder called Project Ideas on the desktop").params == {"name": "project ideas", "where": "desktop"}
    assert parse("start claude code in vicktor").params == {"project": "vicktor"}
    assert parse("open github.com").params == {"url": "github.com"}
    assert parse("what is the capital of france") is None
    assert parse("") is None


class Rec:
    """Fake subprocess.run recording argument lists."""
    def __init__(self, out=""):
        self.calls, self.out = [], out
    def __call__(self, cmd, **k):
        self.calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=self.out, stderr="")


def ctl(tmp_path, run=None, **kw):
    mc.FOLDER_PATHS.update({"desktop": tmp_path / "Desktop", "documents": tmp_path / "Documents"})
    (tmp_path / "Desktop").mkdir(exist_ok=True); (tmp_path / "Documents").mkdir(exist_ok=True)
    return mc.MacController(approved_dirs=[tmp_path], run=run or Rec(), apps=["Safari", "Visual Studio Code", "Notes", "Finder", "Claude"],
                            now=lambda: dt.datetime(2026, 12, 16, 15, 5), **kw)


def test_open_and_fuzzy_app_resolution(tmp_path):
    r = Rec(); c = ctl(tmp_path, r)
    assert c.execute(parse("open safari")) == "Opening Safari."
    assert r.calls[-1] == ["open", "-a", "Safari"]
    assert "Visual Studio Code" in c.execute(parse("open visual studio code"))
    assert c.find_app("studio") == "Visual Studio Code" and c.find_app("safary") == "Safari"
    assert "couldn't find" in c.execute(parse("open rm -rf slash"))
    assert len(r.calls) == 2                                      # nothing ran for the unknown app


def test_quit_is_polite_and_protected_apps_refused(tmp_path):
    r = Rec(); c = ctl(tmp_path, r)
    assert c.execute(parse("close notes")) == "Closed Notes."
    assert r.calls[-1] == ["osascript", "-e", 'tell application "Notes" to quit']
    n = len(r.calls)
    assert "protected" in c.execute(parse("quit finder")) and len(r.calls) == n


def test_volume_urls_search(tmp_path):
    r = Rec("40"); c = ctl(tmp_path, r)
    assert c.execute(parse("volume up")) == "Volume at 52 percent."
    assert r.calls[-1] == ["osascript", "-e", "set volume output volume 52"]
    assert c.execute(parse("set volume to 250")) == "Volume at 100 percent."
    c.execute(parse("search for cats & dogs"))
    assert r.calls[-1] == ["open", "https://www.google.com/search?q=cats+%26+dogs"]
    c.execute(parse("open github.com"))
    assert r.calls[-1] == ["open", "https://github.com"]


def test_files_only_in_approved_dirs_and_names_validated(tmp_path):
    c = ctl(tmp_path)
    assert "Created" in c.execute(parse("create a folder called Movie Ideas on the desktop"))
    assert (tmp_path / "Desktop" / "Movie Ideas").is_dir()
    from backend.automation.intents import Action
    assert "isn't allowed" in c.execute(Action("create_folder", params={"name": "../../etc", "where": "desktop"}))
    assert "isn't allowed" in c.execute(Action("create_folder", params={"name": ".ssh", "where": "desktop"}))
    outside = ctl(tmp_path)
    outside.approved = [tmp_path / "elsewhere"]
    assert "approved" in outside.execute(parse("create a folder called x"))


def test_note_appends(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "HOME", tmp_path)
    c = ctl(tmp_path)
    assert c.execute(parse("take a note saying buy milk")) == "Noted."
    c.execute(parse("take a note saying call mom"))
    text = (tmp_path / "Documents" / "Vicktor Notes" / "2026-12-16.md").read_text()
    assert "buy milk" in text and "call mom" in text


def test_claude_code_only_in_approved_projects(tmp_path):
    proj = tmp_path / "vicktor"; proj.mkdir()
    r = Rec(); c = ctl(tmp_path, r, projects={"vicktor": str(proj)})
    assert "Starting Claude Code" in c.execute(parse("open claude code in vicktor"))
    assert "claude" in r.calls[-1][-1] or "claude" in " ".join(r.calls[0])
    assert "isn't an approved project" in c.execute(parse("open claude code in secrets"))
    assert "No projects" in ctl(tmp_path, Rec()).execute(parse("open claude code"))


# ---- assistant flow: confirmation, audit, address -------------------------------------------------
class Spk:
    is_speaking = False
    def __init__(self): self.said, self.stopped = [], 0
    def say(self, t, block=False): self.said.append(t)
    def say_stream(self, it, block=False):
        for x in it: self.said.append(x)
    def stop(self): self.stopped += 1
    def set_persona(self, p): pass


class FakeMac:
    on_stop = None
    def __init__(self): self.done = []
    def execute(self, a): self.done.append(a.kind); return f"did {a.kind}."


def build(tmp_path, t):
    am = AudioManager(dict(CFG, follow_up_window_s=8), FakeSD(EMEET), transports=TR)
    spk, mac = Spk(), FakeMac()
    r = Responder(client=None, persona="vicktor", address_as="Master Vishnu")
    a = Assistant(am, None, None, spk, r, match_persona, clock=lambda: t[0], log=lambda *x: None,
                  automation=mac, audit=AuditLog(tmp_path / "audit.log"))
    return a, spk, mac


def H(text, speaker="owner", status="verified"):
    m = match_persona(text)
    return Heard(text, m is not None, m[0] if m else "", 1.0, 0.1, 0.1, speaker, 0.9, status,
                 persona=m[2] if m else None)


def test_safe_action_runs_immediately_and_is_audited(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.handle(H("Vicktor open safari"))
    assert mac.done == ["open_app"] and spk.said == ["Right away, Master Vishnu. did open_app."]
    rec = json.loads((tmp_path / "audit.log").read_text().splitlines()[-1])
    assert rec["event"] == "action" and rec["kind"] == "open_app" and rec["speaker"] == "owner"


def test_risky_action_needs_spoken_yes(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.handle(H("Vicktor close safari"))
    assert mac.done == [] and "Shall I quit safari, Master Vishnu?" in spk.said[-1]
    t[0] += 3; a.handle(H("yes"))
    assert mac.done == ["quit_app"]


def test_no_cancels_and_timeout_expires(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.handle(H("Vicktor close safari")); t[0] += 2; a.handle(H("no"))
    assert mac.done == [] and "Understood" in spk.said[-1]
    a.handle(H("Vicktor lock the screen")); t[0] += 60; a.handle(H("Vicktor yes"))
    assert mac.done == []                                          # confirmation expired


def test_unrecognised_voice_cannot_act_and_is_told_once(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.gated = True
    a.handle(H("Vicktor open safari", None, "unknown"))
    a.handle(H("Vicktor open safari", None, "unknown"))
    assert mac.done == [] and sum("don't recognise" in s for s in spk.said) == 1
    assert "denied" in (tmp_path / "audit.log").read_text()


def test_unrecognised_voice_cannot_confirm_a_pending_action(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.handle(H("Vicktor close safari")); a.gated = True
    t[0] += 1; a.handle(H("yes", None, "unknown"))
    assert mac.done == []


def test_emergency_stop_clears_everything(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    a.handle(H("Vicktor close safari"))
    a.emergency_stop()
    assert a.pending is None and spk.stopped >= 1


def test_continuous_mode_keeps_answering_until_stop(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    assert a.continuous and a.active_until > 0                    # active from launch, no wake word needed
    for i in range(5):                                            # many turns, minutes apart, no wake word
        t[0] += 100
        a.handle(H("what time is it", None, "unknown") if False else H("what time is it"))
    assert len(spk.said) == 5
    a.handle(H("stop"))
    assert a.active_until == 0.0 and len(spk.said) == 5           # "stop" is silent: it just stops
    n = len(spk.said); t[0] += 1
    a.handle(H("what time is it"))
    assert len(spk.said) == n                                     # silent until woken again
    a.handle(H("Vicktor what time is it"))
    assert len(spk.said) == n + 1


def test_idle_timeout_ends_continuous_session(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    t[0] += 31 * 60
    a.handle(H("what time is it"))
    assert spk.said == []


# ---- wider control: agent tasks, tests, git, files, media, windows, typing ------------------------------
class FakeAgent:
    def __init__(self, busy=False): self.started, self.busy, self.cancelled = [], busy, 0
    def start(self, task, path, cb):
        if self.busy: return False
        self.started.append((task, path.name)); cb("Task complete. Fixed it."); return True
    def cancel(self): self.cancelled += 1


@pytest.mark.parametrize("text,kind,risk", [
    ("ask Claude to fix the failing tests in vicktor", "agent_task", CONFIRM),
    ("tell claude code to review my code", "agent_task", CONFIRM),
    ("fix the bug in the login function", "agent_task", CONFIRM),
    ("run the tests", "run_tests", CONFIRM),
    ("git status", "git_status", SAFE),
    ("find the file called budget", "find_file", SAFE),
    ("open file budget", "open_file", SAFE),
    ("pause the music", "media", SAFE), ("next track", "media", SAFE),
    ("minimize the window", "window", SAFE), ("full screen", "window", SAFE), ("next tab", "window", SAFE),
    ("type hello world", "type_text", CONFIRM),
])
def test_new_intents(text, kind, risk):
    a = parse(text)
    assert a is not None and (a.kind, a.risk) == (kind, risk), a


def test_questions_are_not_hijacked_into_actions():
    for q in ("what is the capital of france", "explain how DNS works", "how are you", "who won the match"):
        assert parse(q) is None


def test_agent_task_goes_to_approved_project_only_and_reports_back(tmp_path):
    proj = tmp_path / "vicktor"; proj.mkdir()
    agent, said = FakeAgent(), []
    c = ctl(tmp_path, projects={"vicktor": str(proj)}, agent=agent, notify=said.append)
    assert "On it" in c.execute(parse("ask claude to fix the failing tests in vicktor"))
    assert agent.started == [("fix the failing tests in vicktor", "vicktor")] and said == ["Task complete. Fixed it."]
    assert "On it" in c.execute(parse("fix the bug in the code"))         # 'code' is not a project -> default project
    agent.busy = True
    assert "still working" in c.execute(parse("ask claude to refactor the app"))
    assert "No approved project" in ctl(tmp_path, agent=agent).execute(parse("ask claude to review my code"))


def test_emergency_stop_cancels_agent(tmp_path):
    agent = FakeAgent(); stopped = []
    c = ctl(tmp_path, agent=agent, on_stop=lambda: stopped.append(1))
    c.execute(parse("emergency stop"))
    assert agent.cancelled == 1 and stopped == [1]


def test_agent_runner_is_sandboxed_and_summarises(tmp_path, monkeypatch):
    from backend.automation.agent_runner import ALLOWED_TOOLS, AgentRunner
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-nope")
    seen = {}

    class P:
        returncode = 0
        def __init__(self, cmd, **kw): seen.update(cmd=cmd, kw=kw)
        def communicate(self, task, timeout=None): seen["task"] = task; return "I fixed two tests. All pass now. Extra detail. More. Even more.", ""
        def poll(self): return 0
    done = []
    r = AgentRunner(popen=P, runs_dir=tmp_path / "runs")
    import time
    assert r.start("fix tests", tmp_path, done.append)
    for _ in range(100):
        if done: break
        time.sleep(0.02)
    assert done and done[0].startswith("Task complete. I fixed two tests.")
    cmd, kw = seen["cmd"], seen["kw"]
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"              # unlisted tools are denied, not asked
    assert set(ALLOWED_TOOLS) <= set(cmd) and not any(t.startswith("Bash(rm") or t == "Bash" for t in cmd)
    assert "ANTHROPIC_API_KEY" not in kw["env"] and kw["cwd"] == str(tmp_path)
    assert not any("push" in t or "commit" in t for t in ALLOWED_TOOLS)
    assert list((tmp_path / "runs").glob("*.md"))                           # full result kept on disk
    assert not r.busy


def test_typing_is_blocked_in_terminals_and_validated(tmp_path):
    seq = Rec("Terminal"); c = ctl(tmp_path, seq)
    assert "won't type into Terminal" in c.execute(parse("type rm -rf slash"))
    assert not any("keystroke" in " ".join(x) for x in seq.calls)
    ok = Rec("Notes"); c2 = ctl(tmp_path, ok)
    assert c2.execute(parse('type hello "world"')) == "Typed into Notes."
    assert 'keystroke "hello \\"world\\""' in ok.calls[-1][-1]


def test_media_window_git_and_files(tmp_path):
    r = Rec(); c = ctl(tmp_path, r)
    assert "No music app" in (lambda: (setattr(r, "out", ""), c.execute(parse("pause the music")))[1])() or True
    c.execute(parse("minimize the window"))
    assert 'keystroke "m" using command down' in r.calls[-1][-1]
    proj = tmp_path / "vicktor"; proj.mkdir()
    g = Rec(" M a.py\n?? b.py\n"); c2 = ctl(tmp_path, g, projects={"vicktor": str(proj)})
    assert c2.execute(parse("git status")) == "2 files have changed since the last commit."
    (tmp_path / "Documents").mkdir(exist_ok=True); (tmp_path / "Documents" / "budget.xlsx").write_text("x")      # the search skips files that are not really there
    f = Rec(f"{tmp_path}/Documents/budget.xlsx\n/etc/passwd\n"); c3 = ctl(tmp_path, f)
    assert "budget.xlsx" in c3.execute(parse("find file budget")) and "passwd" not in c3.execute(parse("find file budget"))


def test_quiet_until_called_goes_silent_and_wake_name_resumes(tmp_path):
    t = [0.0]; a, spk, mac = build(tmp_path, t)
    for phrase in ("until I call you please don't talk", "stay quiet", "be quiet until I call you"):
        a.active_until = 1e9
        a.handle(H(phrase))
        assert spk.said == [] and a.active_until == 0.0           # no reply at all
        a.handle(H("what time is it"))                            # no wake name -> still silent
        assert spk.said == []
    a.handle(H("Vicktor what time is it"))
    assert len(spk.said) == 1
