"""Claude via the local Claude Code CLI (`claude -p`), so answers use your Claude *subscription*
(Pro/Max) instead of separately-billed API credits. Exposes the small slice of the Anthropic SDK that
Responder uses: client.messages.create(...)."""
from __future__ import annotations

import atexit
import os
import queue
import subprocess
import threading
import time
import tempfile
from types import SimpleNamespace
import json
from typing import Callable, Iterator, List, Optional

from backend.system import claude_switch

from .backup_brain import error_from


def model_alias(model: str) -> str:
    m = (model or "").lower()
    for k in ("opus", "sonnet", "haiku"):
        if k in m:
            return k
    return model


class _Session:
    """One long-lived `claude -p --input-format stream-json` process: it keeps its startup, its loaded system prompt
    and its prompt cache between turns, which is worth 1-2 s per answer compared with starting a process every time."""

    def __init__(self, cmd, env, popen):
        claude_switch.guard()
        self.proc = popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                          env=env, cwd=tempfile.gettempdir())
        self.q: "queue.Queue" = queue.Queue()
        self.known_n = -1            # highest conversation-message number this process has already seen
        self.dead = False
        self.cancelled = False       # killed on purpose (barge-in / stop), not a failure
        self.spec = None             # (model, system) this process was started for
        self.lock = threading.Lock()
        self.last_used = time.time()
        threading.Thread(target=self._read, daemon=True, name="claude-reader").start()

    def _read(self) -> None:
        try:
            for line in self.proc.stdout:
                self.q.put(line)
        except Exception:
            pass
        finally:
            self.dead = True
            self.q.put(None)

    def send(self, text: str) -> None:
        self.proc.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n")
        self.proc.stdin.flush()

    def alive(self) -> bool:
        return not self.dead and self.proc.poll() is None

    def kill(self) -> None:
        self.dead = True
        try:
            self.proc.kill()
        except Exception:
            pass


class ClaudeCodeClient:
    def __init__(self, run: Callable = subprocess.run, timeout: float = 90.0, binary: str = "claude",
                 popen: Callable = subprocess.Popen, persistent: bool = False, idle_s: float = 1200.0):
        self._run, self.timeout, self.binary, self._popen = run, timeout, binary, popen
        self.messages = self
        self.proc = None                      # the live one-shot streaming process, so a barge-in can kill it
        self.persistent, self.idle_s = persistent, idle_s
        self.sessions: dict = {}              # (model, system) -> _Session
        self.current: Optional[_Session] = None
        self.last_first_delta: Optional[float] = None
        self._guard = threading.Lock()
        if persistent:
            atexit.register(self.close)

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
            raise error_from((r.stderr or r.stdout or "claude CLI failed").strip())
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=r.stdout.strip())])

    # -- persistent sessions --------------------------------------------------------------------------------
    def _cmd(self, model: str, system: str) -> list:
        return [self.binary, "-p", "--no-session-persistence", "--model", model_alias(model), "--tools", "",
                "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--include-partial-messages", "--system-prompt", system]

    def _session(self, model: str, system: str) -> _Session:
        key = (model_alias(model), system)
        with self._guard:
            now = time.time()
            for k, sess in list(self.sessions.items()):
                if not sess.alive() or (now - sess.last_used > self.idle_s and not sess.lock.locked()):
                    sess.kill()
                    self.sessions.pop(k, None)
            sess = self.sessions.get(key)
            if sess is None:
                env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
                sess = self.sessions[key] = _Session(self._cmd(model, system), env, self._popen)
                sess.spec = (model, system)
            return sess

    def warm(self, specs) -> None:
        """Start (and prime) a process for each (model, system) in the background, so the first real question is fast."""
        if not self.persistent:
            return
        for model, system in specs:
            threading.Thread(target=self._warm_one, args=(model, system), daemon=True, name="claude-warm").start()

    def _warm_one(self, model: str, system: str) -> None:
        try:
            sess = self._session(model, system)
            if not sess.lock.acquire(blocking=False):
                return                                           # busy answering: it is warm by definition
            try:
                if sess.known_n >= 0 or getattr(sess, "primed", False):
                    return
                sess.send("Reply with exactly one word: OK")
                while True:
                    line = sess.q.get(timeout=self.timeout)
                    if line is None:
                        return
                    try:
                        if json.loads(line).get("type") == "result":
                            break
                    except ValueError:
                        pass
                sess.primed = True
                sess.last_used = time.time()
            finally:
                sess.lock.release()
        except Exception:
            pass

    @staticmethod
    def _message_for(sess: _Session, messages: List[dict]) -> str:
        last = messages[-1]
        n_last = last.get("n")
        if sess.known_n < 0 or n_last is None:
            return ClaudeCodeClient._prompt(messages)             # first real use: give it the whole conversation
        missed = [m for m in messages[:-1] if m.get("n", -1) > sess.known_n]
        if not missed:
            return last["content"]
        lines = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in missed]
        return ("(While you were not the one answering, this happened:\n" + "\n".join(lines) + ")\n\nUser: " + last["content"])

    def stream(self, model: str, system: str, messages: List[dict]) -> Iterator[str]:
        if not self.persistent:
            yield from self._stream_oneshot(model, system, messages)
            return
        sess = self._session(model, system)
        if not sess.lock.acquire(blocking=False):                  # should not happen; do not wait behind a stuck turn
            sess.kill()
            sess = self._session(model, system)
            sess.lock.acquire()
        self.current = sess
        got, ok, t0 = False, False, time.time()
        self.last_first_delta = None
        try:
            sess.send(self._message_for(sess, messages))
            while True:
                try:
                    line = sess.q.get(timeout=30.0 if not got else self.timeout)
                except queue.Empty:
                    raise RuntimeError("claude timed out")
                if line is None:
                    if sess.cancelled:
                        return                                      # we killed it on purpose: end quietly
                    raise RuntimeError("claude process ended")
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("type") == "stream_event":
                    ev = e.get("event", {})
                    if ev.get("type") == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                        if not got:
                            self.last_first_delta = time.time() - t0
                        got = True
                        yield ev["delta"]["text"]
                elif e.get("type") == "rate_limit_event" and (e.get("rate_limit_info") or {}).get("status") == "rejected":
                    raise error_from("rate limit rejected", True)
                elif e.get("type") == "result":
                    if e.get("is_error"):
                        raise error_from(str(e.get("result") or e.get("subtype") or "claude error"))     # never speak an error as if it were an answer
                    if not got and e.get("result"):
                        got = True
                        yield e["result"]
                    break
            ok = True
            n_last = messages[-1].get("n")
            sess.known_n = (n_last + 1) if n_last is not None else -1     # it has seen this turn and its own reply
            sess.last_used = time.time()
        except GeneratorExit:                                       # you talked over it: abandon this process
            sess.cancelled = True
            sess.kill()
            self.warm([sess.spec])                                  # and have a fresh one ready for the next question
            raise
        except Exception as ex:
            sess.kill()
            if got or getattr(ex, "limit", False):
                raise                                               # a usage limit will not clear by retrying in another process
        finally:
            if self.current is sess:
                self.current = None
            if sess.lock.locked():
                sess.lock.release()
            if not ok and sess.dead:
                with self._guard:
                    if self.sessions.get((model_alias(model), system)) is sess:
                        self.sessions.pop((model_alias(model), system), None)
        if not ok and not got:                                       # persistent path failed before any output: one-shot
            yield from self._stream_oneshot(model, system, messages)
        elif not ok and got:
            return

    def close(self) -> None:
        for sess in list(self.sessions.values()):
            sess.kill()
        self.sessions.clear()

    def _stream_oneshot(self, model: str, system: str, messages: List[dict]) -> Iterator[str]:
        """Yield text deltas as Claude produces them (first words arrive in ~1 s instead of waiting for the end)."""
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        cmd = [self.binary, "-p", "--no-session-persistence", "--model", model_alias(model), "--tools", "",
               "--output-format", "stream-json", "--verbose", "--include-partial-messages", "--system-prompt", system]
        t_start = time.time()
        self.last_first_delta = None
        claude_switch.guard()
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
                        if not got:
                            self.last_first_delta = time.time() - t_start
                        got = True
                        yield ev["delta"]["text"]
                elif e.get("type") == "result" and e.get("is_error"):
                    raise error_from(str(e.get("result") or e.get("subtype") or "claude error"))
                elif e.get("type") == "result" and not got and e.get("result"):
                    yield e["result"]              # fallback when partial events are not emitted
            if p.wait(timeout=5) != 0 and not got:
                raise RuntimeError("claude CLI failed")
        finally:
            self.cancel()

    def cancel(self) -> None:
        cur = self.current
        if cur is not None:
            cur.cancelled = True
            cur.kill()                                              # barge-in / stop: abandon the answer being generated
            self.warm([cur.spec])
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
        self.proc = None
