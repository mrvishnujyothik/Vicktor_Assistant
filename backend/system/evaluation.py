"""Phase 7: measure a tree (the live repo or a staged candidate) and compare two measurements honestly.

What it measures: tests passed/failed, the regression set, lint findings, and two code microbenchmarks.
What the verdict means:
  unsafe         a safety gate failed (tests fail, regression cases fail, tests were removed, or the run broke)
  regressed      nothing is broken, but something measurably got worse
  no_regression  nothing got worse. This is NOT a claim that it is better; "improved" lists real gains separately.
Live speech accuracy and Claude's speed cannot be measured on a staged tree, so they are never part of the verdict."""
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

TEST_TIMEOUT = 900
BENCH_TIMEOUT = 120
LINT_TIMEOUT = 120
# a timing must be clearly worse, not just noisy, before it counts as a regression
INTENT_RATIO, INTENT_FLOOR_US = 1.5, 25.0
IMPORT_RATIO, IMPORT_FLOOR_MS = 1.5, 250.0


def _default_runner(cmd: List[str], cwd: str, timeout: int, env: Dict[str, str]) -> Tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    except OSError as e:
        return 127, str(e)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def _count(pattern: str, out: str) -> int:
    m = re.search(pattern, out)
    return int(m.group(1)) if m else 0


@dataclass
class Verdict:
    kind: str                                               # unsafe | regressed | no_regression
    reasons: List[str] = field(default_factory=list)       # why it is unsafe / regressed
    improved: List[str] = field(default_factory=list)      # measured gains, never used to decide the verdict
    deltas: Dict[str, float] = field(default_factory=dict)

    def text(self) -> str:
        if self.kind == "unsafe":
            return "Unsafe. " + " ".join(self.reasons)
        if self.kind == "regressed":
            return "Regressed. " + " ".join(self.reasons)
        gain = (" Measured gains: " + "; ".join(self.improved) + ".") if self.improved else " I measured no gains either."
        return "No regression found." + gain + " That is not proof it is better, only that nothing I can measure got worse."


class Evaluator:
    def __init__(self, repo: Path, state_dir: Path, python: Optional[str] = None,
                 runner: Callable = _default_runner, clock: Callable[[], float] = time.time):
        self.repo = Path(repo)
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        venv = self.repo / ".venv" / "bin" / "python"
        self.python = python or str(venv if venv.exists() else sys.executable)
        self.runner = runner
        self.clock = clock

    # ---- measuring -------------------------------------------------------------------------
    def _env(self, path: Path) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        env.update(PYTHONPATH=str(path), PYTHONWARNINGS="ignore")
        return env

    def _sha(self, path: Path) -> str:
        rc, out = self.runner(["git", "rev-parse", "HEAD"], str(path), 20, self._env(path))
        return out.strip() if rc == 0 else ""

    def run(self, path: Path, label: str = "") -> dict:
        """Measure the tree at `path`. Any step that cannot run is recorded as an error, never as a pass."""
        path = Path(path)
        env = self._env(path)
        errors: List[str] = []
        res = {"label": label, "path": str(path), "sha": self._sha(path), "at": self.clock(), "errors": errors}

        rc, out = self.runner([self.python, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider"], str(path),
                              TEST_TIMEOUT, env)
        res["tests_passed"] = _count(r"(\d+) passed", out)
        res["tests_failed"] = _count(r"(\d+) failed", out) + _count(r"(\d+) error", out)
        if rc == 124:
            errors.append("the test run timed out")
        elif rc not in (0, 1) or (rc != 0 and not res["tests_failed"]):
            errors.append(f"the test run exited with code {rc}")

        rc, out = self.runner([self.python, "-m", "pytest", "-q", "tests/test_regression.py", "-p", "no:cacheprovider"],
                              str(path), TEST_TIMEOUT, env)
        res["regression_passed"] = _count(r"(\d+) passed", out)
        res["regression_failed"] = _count(r"(\d+) failed", out) + _count(r"(\d+) error", out)
        if rc == 124 or (rc != 0 and not res["regression_failed"]):
            errors.append("the regression run did not finish")

        rc, out = self.runner([self.python, "-m", "pyflakes", "backend", "scripts", "tests"], str(path), LINT_TIMEOUT, env)
        if rc in (0, 1):
            res["lint_issues"] = len([ln for ln in out.splitlines() if ln.strip()])
        else:
            res["lint_issues"] = None
            errors.append("the lint check could not run")

        bench = Path(self.repo) / "scripts" / "eval_bench.py"        # always the trusted copy, never the candidate's
        rc, out = self.runner([self.python, str(bench)], str(path), BENCH_TIMEOUT, env)
        try:
            b = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            b = {"error": "the benchmark printed nothing readable"}
        if "error" in b:
            errors.append(b["error"])
            res["intent_us"], res["import_ms"] = None, None
        else:
            res["intent_us"], res["import_ms"] = b["intent_us"], b["import_ms"]
        self._save(res)
        return res

    # ---- storing ---------------------------------------------------------------------------
    def _save(self, res: dict) -> None:
        name = re.sub(r"[^a-zA-Z0-9_.-]", "_", res["label"] or res["sha"][:10] or "run")
        p = self.dir / f"{name}.json"
        p.write_text(json.dumps(res, indent=1))
        os.chmod(p, 0o600)

    def load(self, label: str) -> Optional[dict]:
        p = self.dir / f"{re.sub(r'[^a-zA-Z0-9_.-]', '_', label)}.json"
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None

    def latest_for(self, sha: str) -> Optional[dict]:
        """The newest saved measurement of exactly this commit (Phase 8 refuses to deploy without one)."""
        best = None
        for p in self.dir.glob("*.json"):
            try:
                r = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if sha and r.get("sha") == sha and (best is None or r.get("at", 0) > best.get("at", 0)):
                best = r
        return best

    # ---- comparing -------------------------------------------------------------------------
    @staticmethod
    def compare(before: dict, after: dict) -> Verdict:
        v = Verdict("no_regression")
        for e in after.get("errors", []):
            v.reasons.append(f"The candidate could not be fully measured ({e}).")
        if after.get("tests_failed"):
            v.reasons.append(f"{after['tests_failed']} test(s) fail.")
        if after.get("regression_failed"):
            v.reasons.append(f"{after['regression_failed']} regression case(s) that once went wrong fail again.")
        if after.get("tests_passed", 0) < before.get("tests_passed", 0):
            v.reasons.append(f"Passing tests fell from {before.get('tests_passed')} to {after.get('tests_passed')}: tests were removed or broke.")
        if after.get("regression_passed", 0) < before.get("regression_passed", 0):
            v.reasons.append("Fewer regression cases pass than before.")
        if v.reasons:
            v.kind = "unsafe"
            return v

        def pair(key):
            a, b = before.get(key), after.get(key)
            return (a, b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else (None, None)

        a, b = pair("lint_issues")
        if a is not None:
            v.deltas["lint_issues"] = b - a
            if b > a:
                v.reasons.append(f"Lint findings rose from {a} to {b}.")
            elif b < a:
                v.improved.append(f"lint findings {a} to {b}")
        for key, ratio, floor, unit, name in (("intent_us", INTENT_RATIO, INTENT_FLOOR_US, "µs", "Parsing a command"),
                                              ("import_ms", IMPORT_RATIO, IMPORT_FLOOR_MS, "ms", "Start-up import")):
            a, b = pair(key)
            if a is None:
                continue
            v.deltas[key] = round(b - a, 1)
            if b > a * ratio and b - a > floor:
                v.reasons.append(f"{name} slowed from {a} to {b} {unit}.")
            elif b < a / ratio and a - b > floor:
                v.improved.append(f"{name.lower()} {a} to {b} {unit}")
        if after.get("tests_passed", 0) > before.get("tests_passed", 0):
            v.deltas["tests_added"] = after["tests_passed"] - before["tests_passed"]
            v.improved.append(f"{after['tests_passed'] - before['tests_passed']} more test(s) pass")
        if v.reasons:
            v.kind = "regressed"
        return v
