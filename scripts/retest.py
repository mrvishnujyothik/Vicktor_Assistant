#!/usr/bin/env python3
"""Run the whole test suite ten different ways (order, isolation, hash seeds, strict warnings, static checks, type check/build).
Catches order-dependence, leaked state and flaky tests that a single run hides. Live checks (running app, real audio) are separate:
see scripts/audio_check.py and the desktop smoke test in README."""
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_*.py"))


def run(cmd, env=None, label=""):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONWARNINGS": "ignore", **(env or {})})
    out = (r.stdout + r.stderr).strip().splitlines()
    tail = next((l for l in reversed(out) if "passed" in l or "failed" in l or "error" in l.lower()), out[-1] if out else "")
    return r.returncode == 0, f"{time.time() - t0:5.0f}s  {tail[:110]}", r


def pytest(order, extra=(), env=None):
    return run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *extra, *order], env)


def isolated():
    bad, t0 = [], time.time()
    for f in files:
        r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f], cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "PYTHONWARNINGS": "ignore"})
        if r.returncode != 0:
            bad.append(f)
    return not bad, f"{time.time() - t0:5.0f}s  {len(files)} files, each in its own process" + (f"; FAILED: {bad}" if bad else ""), None


def main():
    rev, a, b = files[::-1], files[:], files[:]
    random.Random(11).shuffle(a)
    random.Random(29).shuffle(b)
    passes = [
        ("1  normal order", lambda: pytest(files)),
        ("2  reversed file order", lambda: pytest(rev)),
        ("3  shuffled files (seed 11)", lambda: pytest(a)),
        ("4  shuffled files (seed 29)", lambda: pytest(b)),
        ("5  random hash seed + stop on 1st failure", lambda: pytest(files, ("-x",), {"PYTHONHASHSEED": "random"})),
        ("6  warnings as errors for our code", lambda: pytest(files, ("-W", "error::SyntaxWarning", "-W", "error::DeprecationWarning:backend"))),
        ("7  every test file in its own process", isolated),
        ("8  pyflakes (lint)", lambda: run([PY, "-m", "pyflakes", "backend", "scripts"])),
        ("9  bandit (security, medium+)", lambda: run([PY, "-m", "bandit", "-q", "-r", "backend", "-ll"])),
        ("10 dashboard type-check + build", lambda: run(["sh", "-c", "cd apps/dashboard && npx tsc --noEmit && npm run build --silent"])),
    ]
    results = []
    for name, fn in passes:
        ok, line, _ = fn()
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name:44} {line}", flush=True)
    print(f"\n{sum(results)}/{len(results)} passes green")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
