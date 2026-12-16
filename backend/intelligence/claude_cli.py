"""Claude via the local Claude Code CLI (`claude -p`), so answers use your Claude *subscription*
(Pro/Max) instead of separately-billed API credits. Exposes the small slice of the Anthropic SDK that
Responder uses: client.messages.create(...)."""
from __future__ import annotations

import os
import subprocess
import tempfile
from types import SimpleNamespace
from typing import Callable, List, Optional


def model_alias(model: str) -> str:
    m = (model or "").lower()
    for k in ("opus", "sonnet", "haiku"):
        if k in m:
            return k
    return model


class ClaudeCodeClient:
    def __init__(self, run: Callable = subprocess.run, timeout: float = 90.0, binary: str = "claude"):
        self._run, self.timeout, self.binary = run, timeout, binary
        self.messages = self

    @staticmethod
    def _prompt(messages: List[dict]) -> str:
        if len(messages) == 1:
            return messages[0]["content"]
        lines = []
        for m in messages[:-1]:
            lines.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}")
        return ("Conversation so far:\n" + "\n".join(lines) +
                f"\n\nReply to the user's latest message only.\nUser: {messages[-1]['content']}")

    def create(self, model: str, system: str, messages: List[dict], max_tokens: Optional[int] = None, **_):
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}   # force subscription auth
        cmd = [self.binary, "-p", "--no-session-persistence", "--model", model_alias(model),
               "--tools", "", "--system-prompt", system]
        r = self._run(cmd, input=self._prompt(messages), capture_output=True, text=True, timeout=self.timeout,
                      env=env, cwd=tempfile.gettempdir())          # neutral cwd: no project context loaded
        if r.returncode != 0 or not r.stdout.strip():
            raise RuntimeError((r.stderr or "claude CLI failed").strip()[:200])
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=r.stdout.strip())])
