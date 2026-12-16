"""Spawn child processes without fork().

Why: on macOS, fork() in a process that has loaded PyTorch (OpenMP) and runs several threads can crash the *child*
inside libomp's atfork handler ("Python quit unexpectedly" dialogs) and corrupt the parent's heap. posix_spawn
never runs those handlers. Python 3.9 only uses posix_spawn when close_fds=False, the executable is an absolute
path and cwd is not used, so this patch arranges exactly that for every subprocess call in the process."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys

_installed = False


def _which(name: str, path: str) -> str:
    for d in path.split(os.pathsep):
        cand = os.path.join(d, name)
        if d and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return ""


def install() -> bool:
    global _installed
    if _installed or sys.platform != "darwin" or not getattr(subprocess, "_USE_POSIX_SPAWN", False):
        return False
    orig = subprocess.Popen.__init__

    def init(self, args, *a, **kw):
        try:
            if (isinstance(args, (list, tuple)) and args and not kw.get("shell") and kw.get("preexec_fn") is None
                    and not kw.get("pass_fds") and not kw.get("start_new_session") and not a):
                argv = [os.fspath(x) for x in args]
                exe = kw.get("executable") or argv[0]
                if not os.path.isabs(exe):
                    found = _which(exe, (kw.get("env") or os.environ).get("PATH", os.defpath))
                    if found:
                        exe = found
                if os.path.isabs(exe):
                    cwd = kw.pop("cwd", None)
                    if cwd is not None:                       # posix_spawn has no cwd: let a tiny shell chdir then exec
                        argv = ["/bin/sh", "-c", 'cd "$0" && exec "$@"', os.fspath(cwd), exe] + argv[1:]
                        exe = "/bin/sh"
                    kw["close_fds"] = False                  # PEP 446: our fds are non-inheritable, so this is safe
                    kw["executable"] = exe
                    args = argv
        except Exception as e:  # never break a subprocess call because of this patch
            print(f"safe_subprocess fallback: {e!r}", file=sys.stderr)
        orig(self, args, *a, **kw)

    subprocess.Popen.__init__ = init
    _installed = True
    return True
