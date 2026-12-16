import subprocess
import sys

import pytest

from backend.util import safe_subprocess

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")


@pytest.fixture(autouse=True)
def patched():
    orig = subprocess.Popen.__init__
    safe_subprocess._installed = False
    safe_subprocess.install()
    yield
    subprocess.Popen.__init__ = orig
    safe_subprocess._installed = False


def test_children_are_spawned_without_fork(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fork_exec was used")
    monkeypatch.setattr(subprocess, "_posixsubprocess", type("M", (), {"fork_exec": boom}), raising=False)
    r = subprocess.run(["echo", "hello"], capture_output=True, text=True)       # relative exe, pipes
    assert r.stdout.strip() == "hello"
    assert subprocess.run(["pwd"], capture_output=True, text=True, cwd="/tmp").stdout.strip() in ("/tmp", "/private/tmp")


def test_streaming_popen_with_stdin_stdout_still_works():
    p = subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env={"PATH": "/bin:/usr/bin"})
    p.stdin.write("ping\n"); p.stdin.close()
    assert p.stdout.read().strip() == "ping" and p.wait() == 0


def test_error_behaviour_unchanged():
    with pytest.raises(FileNotFoundError):
        subprocess.run(["definitely-not-a-real-binary-xyz"])
    assert subprocess.run(["false"]).returncode == 1
    assert subprocess.run(["sh", "-c", "exit 3"]).returncode == 3
