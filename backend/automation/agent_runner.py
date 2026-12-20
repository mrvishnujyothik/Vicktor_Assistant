"""Runs a spoken coding/analysis task through headless Claude Code (your subscription) inside ONE approved
project folder. Allowed: read/search, edit/write files, read-only git, the project's test runner.
Everything else (arbitrary shell, git commit/push, network tools) is denied, not asked."""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from backend.system import claude_switch
from backend.voice.assistant_text import first_sentences  # small helper kept in its own module

ALLOWED_TOOLS = ["Read", "Glob", "Grep", "Edit", "Write", "Bash(git status:*)", "Bash(git diff:*)",
                 "Bash(git log:*)", "Bash(.venv/bin/pytest:*)", "Bash(python3 -m pytest:*)"]
SYSTEM = ("You are working for the user through a voice assistant. Stay inside the current directory. "
          "Do not commit, push, install packages or delete files. When finished, reply with a plain-spoken "
          "summary of at most four short sentences: what you found or changed and what is left. No markdown.")
RUNS = Path(__file__).resolve().parents[2] / "data" / "agent_runs"


class AgentRunner:
    def __init__(self, popen: Callable = subprocess.Popen, timeout: float = 900.0, binary: str = "claude",
                 runs_dir: Path = RUNS, model: str = "sonnet"):
        self._popen, self.timeout, self.binary, self.runs_dir, self.model = popen, timeout, binary, runs_dir, model
        self.proc = None
        self.busy = False

    def start(self, task: str, project_dir: Path, on_done: Callable[[str], None]) -> bool:
        if self.busy:
            return False
        if claude_switch.local_only():
            on_done("Claude is switched off, so I can't run coding tasks right now.")
            return True
        self.busy = True
        threading.Thread(target=self._work, args=(task, Path(project_dir), on_done), daemon=True, name="agent").start()
        return True

    def _work(self, task: str, cwd: Path, on_done: Callable[[str], None]) -> None:
        summary = "The task failed."
        try:
            env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}   # use the subscription
            cmd = [self.binary, "-p", "--no-session-persistence", "--model", self.model,
                   "--permission-mode", "dontAsk", "--allowedTools", *ALLOWED_TOOLS,
                   "--append-system-prompt", SYSTEM]
            claude_switch.guard()
            self.proc = self._popen(cmd, cwd=str(cwd), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
            out, err = self.proc.communicate(task, timeout=self.timeout)
            if self.proc.returncode == 0 and out.strip():
                self.runs_dir.mkdir(parents=True, exist_ok=True)
                (self.runs_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.md").write_text(f"# Task\n{task}\n\n# Result\n{out}\n")
                summary = "Task complete. " + first_sentences(out, 4)
            elif self.proc.returncode in (-15, -9):
                summary = "The task was stopped."
            else:
                summary = f"The task failed. {(err or '').strip()[:120]}"
        except subprocess.TimeoutExpired:
            self.cancel()
            summary = "The task took too long, so I stopped it."
        except Exception as e:
            summary = f"The task could not start: {type(e).__name__}."
        finally:
            self.busy, self.proc = False, None
            on_done(summary)

    def cancel(self) -> None:
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()
