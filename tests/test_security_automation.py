"""Hostile spoken/typed input must never become a shell command, escape an approved folder, or break out of AppleScript."""
import os
import subprocess
from pathlib import Path

import pytest

from backend.automation.intents import parse
from backend.automation.mac_controller import MacController

HOSTILE = [
    'open safari"; do shell script "touch /tmp/pwned"; "', "open $(touch /tmp/pwned)", "open `touch /tmp/pwned`",
    "open safari && rm -rf ~", "open safari | sh", "create folder ../../../../tmp/pwned on desktop",
    "create folder /etc/evil on desktop", "create folder ..\\..\\x", "take a note saying \" & (do shell script \"id\") & \"",
    "find file ../../../etc/passwd", "open file ../../.ssh/id_rsa", "open folder /etc", "type \" & (do shell script \"id\") & \"",
    "search for \"; rm -rf ~; \"", "close finder", "quit terminal", "set the volume to 1000; reboot", "open ../../bin/sh",
    "ask claude to run rm -rf / in vicktor", "open file ~/.ssh", "create folder ~/../x", "open \x00safari",
]


class Rec:
    def __init__(self): self.calls = []
    def __call__(self, cmd, *a, **k):
        self.calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")


@pytest.fixture
def mac(tmp_path):
    home = tmp_path / "home"
    for d in ("Desktop", "Documents", "Downloads", "Pictures"):
        (home / d).mkdir(parents=True)
    (home / "Documents" / "budget.xlsx").write_text("x")
    rec = Rec()
    m = MacController(approved_dirs=[home / d for d in ("Desktop", "Documents", "Downloads", "Pictures")],
                      run=rec, apps=["Safari", "Notes", "Finder", "Terminal"])
    m.rec, m.home = rec, home
    return m


def flat(cmd):
    return " ".join(cmd) if isinstance(cmd, (list, tuple)) else str(cmd)


@pytest.mark.parametrize("text", HOSTILE)
def test_hostile_input_never_runs_a_shell_or_touches_files_outside_approved_folders(mac, text):
    act = parse(text)
    if act is None:
        return
    assert not os.path.exists("/tmp/pwned")
    # (risky actions would first need a spoken yes; they are executed directly here to see what they would do)
    mac.execute(act)
    for cmd in mac.rec.calls:
        assert isinstance(cmd, (list, tuple)), "a command string would imply shell=True"
        assert cmd[0] in ("open", "osascript", "screencapture", "pmset", "mdfind", "git", "caffeinate") or cmd[0].endswith("pytest"), cmd
    assert not os.path.exists("/tmp/pwned")
    outside = {p for p in Path("/tmp").glob("pwned*")}
    assert not outside
    assert not (mac.home.parent / "pwned").exists() and not (mac.home / "x").exists()


def test_applescript_strings_are_escaped(mac):
    mac.execute(parse('take a note saying hello" & (do shell script "id") & "x'))
    mac.execute(parse('type hi" & (do shell script "id") & "'))
    for cmd in mac.rec.calls:
        if cmd[0] == "osascript":
            script = cmd[-1]
            # every double quote that came from the user must be backslash-escaped inside the script
            assert 'do shell script "id"' not in script.replace('\\"', "")


def test_folders_are_created_only_inside_approved_places(mac):
    for name in ("../../escape", "/etc/evil", "a/../../b", "..", "ok name"):
        mac.execute(parse(f"create folder {name} on desktop"))
    created = [p for p in mac.home.rglob("*") if p.is_dir()]
    assert all(str(p).startswith(str(mac.home)) for p in created)
    assert not (mac.home.parent / "escape").exists() and not Path("/etc/evil").exists() and not (mac.home / "b").exists()


def test_files_outside_approved_folders_cannot_be_opened_or_found(mac):
    for t in ("open file ../../../etc/passwd", "open file /etc/passwd", "find file passwd"):
        mac.rec.calls.clear()
        out = mac.execute(parse(t))
        assert not any("/etc/passwd" in flat(c) for c in mac.rec.calls), (t, out)


def test_protected_apps_cannot_be_quit(mac):
    for app in ("finder", "terminal", "claude", "system settings"):
        mac.rec.calls.clear()
        mac.execute(parse(f"close {app}"))
        assert not any("quit" in flat(c).lower() for c in mac.rec.calls), app


def test_the_tests_really_exercise_the_executors(mac):
    mac.execute(parse("open safari"))
    mac.execute(parse('type hi" & (do shell script "id") & "'))
    assert any(c[0] == "open" for c in mac.rec.calls)
    script = [c[-1] for c in mac.rec.calls if c[0] == "osascript" and "keystroke" in c[-1]]
    assert script and 'keystroke "hi\\" & (do shell script \\"id\\") & \\""' in script[0]      # quotes arrive escaped
