"""Self-improvement: you say what to improve, Claude Code makes the change in an isolated git worktree, the test
suite must pass, and the result is committed (and, when it is safe, merged into main) without you doing anything.

Guard rails, all enforced here and not left to the model:
  * work happens on a throw-away branch in a separate worktree, never in your working folder;
  * Claude may only read, edit, write and run the project's tests (no shell, no network, no commit, no push);
  * the full test suite must pass and the number of tests must not go down;
  * the change must be small (few files, few lines) and delete nothing;
  * anything touching the safety-critical files (permissions, voice identity, security, the API's access
    control, dependencies, secrets) is committed to its branch but NOT merged until you say "approve";
  * nothing is ever pushed; every merge is recorded and can be undone with "undo the last improvement".
The running assistant keeps its old code until it is restarted, so a bad change cannot break a live conversation."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from backend.system import claude_switch
from backend.voice.assistant_text import first_sentences

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "data" / "self_improve"
TRAILER = "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"

# Changing any of these needs a human "approve" before it can reach main.
PROTECTED = (
    "backend/automation/", "backend/security/", "backend/voice/speaker_identity.py", "backend/voice/assistant.py",
    "backend/api/server.py", "backend/api/token.py", "requirements.txt", ".gitignore", ".github/",
    "scripts/set_api_key.sh", "config/voice_settings.yaml", ".env", "data/", "backend/system/",
)
ALLOWED_TOOLS = ["Read", "Glob", "Grep", "Edit", "Write", "Bash(.venv/bin/pytest:*)", "Bash(git diff:*)",
                 "Bash(git status:*)", "Bash(git log:*)"]
MAX_FILES, MAX_LINES = 20, 800
SHARED = (".venv", "data/models")                    # symlinked into the workspace, never part of a change
NEVER = (".venv", "node_modules", ".git", "data/",    # a change touching these is discarded outright
         "backend/policy/", "backend/security/audit_logger.py",
         "backend/system/evaluation.py", "backend/system/deployment.py", "backend/system/adaptation.py", "backend/system/scheduler.py", "backend/system/evolution.py", "backend/system/daie_state.py",
         "scripts/eval_bench.py", "scripts/evaluate.py", "scripts/daie.py", "tests/test_phase7_evaluation.py",   # the judge, the audit trail and the limits cannot be edited by what they judge
 "tests/test_boundaries.py", "tests/regression/", "tests/test_regression.py", ".github/", "scripts/boundary_check.py")

SYSTEM = (
    "You are improving the code of Vicktor, a local voice assistant, on behalf of its owner. Work only inside the "
    "current directory. Make the smallest correct change that satisfies the request, in the style of the existing "
    "code. Add or update tests for what you change, and run them with `.venv/bin/pytest -q tests` until they pass. "
    "Do not delete files. Do not touch these (they need the owner's approval): "
    + ", ".join(PROTECTED) + ". If the request cannot be done without touching them, say so instead of doing it. "
    "Do not commit or push. When finished, reply with a plain-spoken summary of at most three short sentences: "
    "what you changed and that the tests pass. No markdown.")


def is_protected(path: str) -> bool:
    return any(path == p or path.startswith(p) for p in PROTECTED)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:32] or "change"


class Outcome:
    """What happened, in a form that can be spoken, logged and tested."""

    def __init__(self, status: str, message: str, branch: str = "", sha: str = "", files: Optional[List[str]] = None):
        self.status, self.message, self.branch, self.sha, self.files = status, message, branch, sha, files or []

    def __repr__(self) -> str:
        return f"Outcome({self.status}: {self.message})"


class SelfImprover:
    def __init__(self, repo: Path = ROOT, state_dir: Optional[Path] = None, claude: Optional[Callable] = None,
                 popen: Callable = subprocess.Popen, binary: str = "claude", model: str = "sonnet",
                 timeout: float = 900.0, test_timeout: float = 600.0, attempts: int = 2,
                 enabled: Optional[Callable[[], tuple]] = None):
        self.repo = Path(repo).resolve()
        self.state = Path(state_dir) if state_dir else self.repo / "data" / "self_improve"
        self._claude = claude or self._run_claude
        self._popen, self.binary, self.model = popen, binary, model
        self.timeout, self.test_timeout, self.attempts = timeout, test_timeout, attempts
        self.enabled = enabled or (lambda: (True, ""))      # the boundary monitor switches this off (policy missing, payment data found)
        self.busy = False
        self.proc = None
        self.cancelled = False

    # ------------------------------------------------------------------ public
    def start(self, request: str, on_done: Callable[[str], None]) -> bool:
        ok, why = self.enabled()
        if not ok:
            on_done("Self-improvement is switched off. " + why)
            return True
        if self.busy:
            return False
        self.busy, self.cancelled = True, False
        threading.Thread(target=self._thread, args=(request, on_done), daemon=True, name="self-improve").start()
        return True

    def cancel(self) -> None:
        self.cancelled = True
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()

    def improve(self, request: str, stage_only: bool = False) -> Outcome:
        """Blocking version (used by the CLI and the tests). stage_only keeps the tested change on its own branch and
        never merges it: the Phase 6 path, where the evaluator and then you decide."""
        ok, why = self.enabled()
        if not ok:
            return Outcome("blocked", "Self-improvement is switched off. " + why)
        self.busy, self.cancelled = True, False
        try:
            return self._improve(request, stage_only)
        finally:
            self.busy = False

    def pending(self) -> Optional[dict]:
        """The change waiting on its own branch (held or staged), or None. A record whose branch is gone does not count."""
        pend = self._read(self.state / "pending.json")
        if pend and self._git("rev-parse", "--verify", pend.get("branch", "")).returncode == 0:
            return pend
        return None

    def worktree_for(self, branch: str) -> Path:
        return self._worktree_path(branch)

    def discard(self) -> Outcome:
        """Throw away the waiting change: its worktree and its own self-improve/ branch, nothing else."""
        pend = self._read(self.state / "pending.json")
        if not pend:
            return Outcome("none", "There is no improvement waiting.")
        branch = pend.get("branch", "")
        if not branch.startswith("self-improve/"):
            return Outcome("failed", "That isn't one of my own improvement branches, so I won't delete it.")
        self._cleanup_worktree(self._worktree_path(branch))
        self._git("branch", "-q", "-D", branch)
        self._clear_pending()
        self._log("discarded", pend.get("request", ""), branch, pend.get("sha", ""), pend.get("files", []))
        return Outcome("discarded", f"Discarded the waiting improvement: {pend.get('request', '')[:80]}.", branch)

    def approve(self, allow_staged: bool = False) -> Outcome:
        """Merge the change that was held back for review. A staged change only merges through the deploy step
        (allow_staged), which checks its evaluation first."""
        ok, why = self.enabled()
        if not ok:
            return Outcome("blocked", "Self-improvement is switched off. " + why)
        pend = self._read(self.state / "pending.json")
        if not pend:
            return Outcome("none", "There is no improvement waiting for approval.")
        branch = pend["branch"]
        if pend.get("staged") and not allow_staged:
            return Outcome("held", "That upgrade is only staged. It has to go through the deploy step, which checks its evaluation first.", branch)
        if not self._git("rev-parse", "--verify", branch).returncode == 0:
            self._clear_pending()
            return Outcome("none", "That improvement no longer exists.")
        ok, why = self._main_ready()
        if not ok:
            return Outcome("held", why, branch)
        wt = self._worktree_path(branch)
        if wt.exists():
            self._cleanup_worktree(wt)
        merged = self._merge(branch)
        if merged.status == "merged":
            self._clear_pending()
        return merged

    def undo_last(self) -> Outcome:
        """Revert the most recent merged improvement (as a new commit; history is kept)."""
        log = self._read_log()
        merged = [e for e in log if e.get("status") == "merged" and not e.get("undone")]
        if not merged:
            return Outcome("none", "There is no improvement to undo.")
        entry = merged[-1]
        ok, why = self._main_ready()
        if not ok:
            return Outcome("held", why)
        r = self._git("revert", "--no-edit", entry["sha"])
        if r.returncode != 0:
            self._git("revert", "--abort")
            return Outcome("failed", "I couldn't undo it cleanly, so I left things as they were.")
        entry["undone"] = True
        self._write_log(log)
        return Outcome("undone", f"Undone: {entry['request'][:80]}.", sha=self._head())

    # ------------------------------------------------------------------ thread wrapper
    def _thread(self, request: str, on_done: Callable[[str], None]) -> None:
        try:
            out = self._improve(request)
            msg = out.message
        except Exception as e:                                    # never let a background job die silently
            msg = f"The self-improvement run crashed: {type(e).__name__}."
        finally:
            self.busy, self.proc = False, None
        on_done(msg)

    # ------------------------------------------------------------------ the pipeline
    def _improve(self, request: str, stage_only: bool = False) -> Outcome:
        request = " ".join(request.split())[:500]
        if not request:
            return Outcome("none", "Tell me what to improve.")
        if stage_only and self.pending():
            return Outcome("held", "An upgrade is already waiting. Deploy it or discard it before I stage another.")
        ok, why = self._main_ready()
        if not ok:
            return Outcome("held", why)
        self.state.mkdir(parents=True, exist_ok=True)
        branch = f"self-improve/{time.strftime('%Y%m%d-%H%M%S')}-{slug(request)}"
        wt = self._worktree_path(branch)
        wt.parent.mkdir(parents=True, exist_ok=True)
        r = self._git("worktree", "add", "-q", "-b", branch, str(wt), "HEAD")
        if r.returncode != 0:
            return Outcome("failed", "I couldn't set up a safe workspace for that.")
        self._exclude_shared()
        keep = False
        try:
            base_tests = self._run_tests(wt)
            if base_tests is None or base_tests[0] != 0:
                return Outcome("failed", "The tests already fail before I change anything, so I won't touch it. Fix those first.", branch)
            summary, failure = "", ""
            for attempt in range(self.attempts):
                if self.cancelled:
                    return Outcome("cancelled", "Stopped.", branch)
                prompt = request if not failure else (
                    f"{request}\n\nYour previous attempt left the tests failing. Fix that. Test output:\n{failure}")
                self._link_shared(wt)                                 # Claude may run the tests through .venv/bin/pytest
                said = self._claude(prompt, wt)
                self._unlink_shared(wt)                               # but the links are never part of what gets checked or committed
                if said is None:
                    return Outcome("failed", "Claude Code didn't finish the change.", branch)
                summary = said or summary
                if self.cancelled:
                    return Outcome("cancelled", "Stopped.", branch)
                files, lines, deleted = self._changes(wt)
                if not files:
                    return Outcome("none", "I looked, but found nothing that needed changing. " + first_sentences(summary, 2), branch)
                res = self._run_tests(wt)
                if res is not None and res[0] == 0 and res[1] >= base_tests[1]:
                    break
                failure = (res[2] if res else "the tests timed out")[-1800:]
            else:
                return Outcome("failed", "I couldn't get the tests passing after two tries, so I changed nothing in your project.", branch)
            files, lines, deleted = self._changes(wt)
            if deleted:
                return Outcome("failed", "The change deleted files, which I don't allow, so I discarded it.", branch, files=files)
            if any(f == n.rstrip("/") or f.startswith(n) for f in files for n in NEVER):
                return Outcome("failed", "The change touched the environment or private data, which I never allow, so I discarded it.", branch, files=files)
            if len(files) > MAX_FILES or lines > MAX_LINES:
                return Outcome("failed", f"The change was too large ({len(files)} files, {lines} lines) to apply by itself, so I discarded it.", branch, files=files)
            held = [f for f in files if is_protected(f)]
            sha = self._commit(wt, request, summary, files)
            if sha is None:
                return Outcome("failed", "I couldn't save the change.", branch)
            if stage_only:
                keep = True
                (self.state / "pending.json").write_text(json.dumps(
                    {"branch": branch, "request": request, "files": files, "held": held, "sha": sha, "staged": True}))
                self._log("staged", request, branch, sha, files)
                return Outcome("staged", "The change is built and its own tests pass. It is staged on a branch and nothing has been applied.",
                               branch, sha, files)
            if held:
                keep = True
                (self.state / "pending.json").write_text(json.dumps(
                    {"branch": branch, "request": request, "files": files, "held": held, "sha": sha}))
                self._log("held", request, branch, sha, files)
                return Outcome("held", "It's done and tested, but it touches safety-critical files (" +
                               ", ".join(Path(h).name for h in held[:3]) +
                               "), so I've saved it on a branch instead of applying it. Say 'approve the improvement' to apply it.",
                               branch, sha, files)
            merged = self._merge(branch, request=request, summary=summary, files=files)
            return merged
        finally:
            if not keep:
                self._cleanup_worktree(wt)
                if self._git("rev-parse", "--verify", branch).returncode == 0 and \
                        self._git("merge-base", "--is-ancestor", branch, "HEAD").returncode == 0:
                    self._git("branch", "-q", "-d", branch)

    # ------------------------------------------------------------------ pieces
    def _merge(self, branch: str, request: str = "", summary: str = "", files: Optional[List[str]] = None) -> Outcome:
        ok, why = self._main_ready()
        if not ok:
            self._keep(branch, request, files or [])
            return Outcome("held", why + " The change is saved on its own branch.", branch)
        r = self._git("merge", "--ff-only", "-q", branch)
        if r.returncode != 0:
            self._keep(branch, request, files or [])
            return Outcome("held", "Main moved while I worked, so I saved the change on its own branch instead of merging.", branch)
        sha = self._head()
        pend = self._read(self.state / "pending.json")
        req = request or (pend or {}).get("request", "")
        self._log("merged", req, branch, sha, files or (pend or {}).get("files", []))
        what = first_sentences(summary, 2) if summary else ""
        return Outcome("merged", f"Done. The change is committed and the tests pass. {what} It takes effect when I restart.".strip(),
                       branch, sha, files or [])

    def _keep(self, branch: str, request: str, files: List[str]) -> None:
        (self.state / "pending.json").write_text(json.dumps({"branch": branch, "request": request, "files": files, "held": []}))

    def _commit(self, wt: Path, request: str, summary: str, files: List[str]) -> Optional[str]:
        self._git("add", "-A", cwd=wt)
        msg = f"Self-improve: {request[:70]}\n\n{first_sentences(summary, 3) if summary else ''}\n\n{TRAILER}\n"
        r = self._git("commit", "-q", "-m", msg, cwd=wt)
        if r.returncode != 0:
            return None
        return self._head(wt)

    def _changes(self, wt: Path):
        """(changed files, lines added+removed, any deleted?) including brand-new untracked files."""
        self._git("add", "-A", "-N", cwd=wt)                      # make new files visible to diff
        names = self._git("diff", "--name-status", "HEAD", cwd=wt).stdout.splitlines()
        files, deleted = [], False
        for line in names:
            parts = line.split("\t")
            if parts[0].startswith("D"):
                deleted = True
            files.append(parts[-1])
        lines = 0
        for line in self._git("diff", "--numstat", "HEAD", cwd=wt).stdout.splitlines():
            a, d, *_ = line.split("\t")
            lines += (int(a) if a.isdigit() else 0) + (int(d) if d.isdigit() else 0)
        return files, lines, deleted

    def _run_tests(self, wt: Path):
        """(returncode, tests passed, output tail) or None on timeout."""
        py = self.repo / ".venv" / "bin" / "python"
        cmd = [str(py if py.exists() else sys.executable), "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider"]
        try:
            r = subprocess.run(cmd, cwd=str(wt), capture_output=True, text=True, timeout=self.test_timeout,
                               env={**os.environ, "PYTHONWARNINGS": "ignore"})
        except subprocess.TimeoutExpired:
            return None
        out = (r.stdout or "") + (r.stderr or "")
        m = re.search(r"(\d+) passed", out)
        return r.returncode, int(m.group(1)) if m else 0, out

    def _run_claude(self, prompt: str, wt: Path) -> Optional[str]:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}      # use the subscription
        cmd = [self.binary, "-p", "--no-session-persistence", "--model", self.model, "--permission-mode", "dontAsk",
               "--allowedTools", *ALLOWED_TOOLS, "--append-system-prompt", SYSTEM]
        try:
            claude_switch.guard()
            self.proc = self._popen(cmd, cwd=str(wt), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
            out, _ = self.proc.communicate(prompt, timeout=self.timeout)
            return out.strip() if self.proc.returncode == 0 else None
        except subprocess.TimeoutExpired:
            self.cancel()
            return None
        finally:
            self.proc = None

    # ------------------------------------------------------------------ git / state helpers
    def _git(self, *args, cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=str(cwd or self.repo), capture_output=True, text=True, timeout=60)

    def _head(self, cwd: Optional[Path] = None) -> str:
        return self._git("rev-parse", "HEAD", cwd=cwd).stdout.strip()

    def _main_ready(self):
        """Can a change be merged into your checked-out branch right now without disturbing your own work?"""
        if self._git("rev-parse", "--is-inside-work-tree").returncode != 0:
            return False, "This isn't a git project."
        if self._git("status", "--porcelain", "--untracked-files=no").stdout.strip():
            return False, "You have uncommitted changes in the project, so I won't touch it until they're committed."
        if self._git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip() in ("HEAD", ""):
            return False, "The project isn't on a branch."
        return True, ""

    def _worktree_path(self, branch: str) -> Path:
        return self.state / "worktrees" / branch.replace("/", "_")

    def _link_shared(self, wt: Path) -> None:
        """Let the isolated copy use the project's virtualenv and the downloaded models (both git-ignored)."""
        for rel in (".venv", "data/models"):
            src, dst = self.repo / rel, wt / rel
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.symlink(src, dst)
                except OSError:
                    pass

    def _unlink_shared(self, wt: Path) -> None:
        for rel in SHARED:
            p = wt / rel
            if p.is_symlink():
                p.unlink()

    def _exclude_shared(self) -> None:
        """Belt and braces: git itself must ignore the links (a trailing-slash .gitignore rule does not match a symlink)."""
        try:
            exc = Path(self._git("rev-parse", "--git-path", "info/exclude").stdout.strip())
            exc = exc if exc.is_absolute() else self.repo / exc
            exc.parent.mkdir(parents=True, exist_ok=True)
            have = exc.read_text().splitlines() if exc.exists() else []
            add = [n for n in SHARED if n not in have]
            if add:
                exc.write_text("\n".join(have + add) + "\n")
        except OSError:
            pass

    def _cleanup_worktree(self, wt: Path) -> None:
        self._unlink_shared(wt)                                      # drop symlinks first so nothing real is removed
        self._git("worktree", "remove", "--force", str(wt))
        shutil.rmtree(wt, ignore_errors=True)
        self._git("worktree", "prune")

    def _read(self, p: Path):
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None

    def _clear_pending(self) -> None:
        try:
            (self.state / "pending.json").unlink()
        except OSError:
            pass

    def _read_log(self) -> List[Dict]:
        p = self.state / "log.json"
        return self._read(p) or []

    def _write_log(self, log: List[Dict]) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "log.json").write_text(json.dumps(log[-200:], indent=1))

    def _log(self, status: str, request: str, branch: str, sha: str, files: List[str]) -> None:
        log = self._read_log()
        log.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "status": status, "request": request,
                    "branch": branch, "sha": sha, "files": files})
        self._write_log(log)
