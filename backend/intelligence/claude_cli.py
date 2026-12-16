"""Claude via the local Claude Code CLI (`claude -p`), so answers use your Claude *subscription*
(Pro/Max) instead of separately-billed API credits. Exposes the small slice of the Anthropic SDK that
Responder uses: client.messages.create(...)."""
from __future__ import annotations

import os
import subprocess
import tempfile
from types import SimpleNamespace
import json
from typing import Callable, Iterator, List, Optional


def model_alias(model: str) -> str:
    m = (model or "").lower()
    for k in ("opus", "sonnet", "haiku"):
        if k in m:
            return k
    return model


class ClaudeCodeClient:
    def __init__(self, run: Callable = subprocess.run, timeout: float = 90.0, binary: str = "claude",
                 popen: Callable = subprocess.Popen):
        self._run, self.timeout, self.binary, self._popen = run, timeout, binary, popen
        self.messages = self
        self.proc = None                      # the live streaming process, so a barge-in can kill it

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

    def stream(self, model: str, system: str, messages: List[dict]) -> Iterator[str]:
        """Yield text deltas as Claude produces them (first words arrive in ~1 s instead of waiting for the end)."""
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        cmd = [self.binary, "-p", "--no-session-persistence", "--model", model_alias(model), "--tools", "",
               "--output-format", "stream-json", "--verbose", "--include-partial-messages", "--system-prompt", system]
        p = self.proc = self._popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    text=True, env=env, cwd=tempfile.gettempdir())
        try:
            p.stdin.write(self._prompt(messages))
            p.stdin.close()
            got = False
            for line in p.stdout:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("type") == "stream_event":
                    ev = e.get("event", {})
                    if ev.get("type") == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                        got = True
                        yield ev["delta"]["text"]
                elif e.get("type") == "result" and not got and e.get("result"):
                    yield e["result"]              # fallback when partial events are not emitted
            if p.wait(timeout=5) != 0 and not got:
                raise RuntimeError("claude CLI failed")
        finally:
            self.cancel()

    def cancel(self) -> None:
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
        self.proc = None
