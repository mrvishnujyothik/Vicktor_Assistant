#!/usr/bin/env python3
"""Tell Vicktor what to improve; it fixes, tests and commits it by itself (see backend/automation/self_improver.py).

  scripts/self_improve.py "make the first spoken chunk shorter"     work on a request
  scripts/self_improve.py                                            work on the problems you reported by voice
  scripts/self_improve.py --approve                                  apply a change that was held for review
  scripts/self_improve.py --undo                                     undo the last applied improvement
  scripts/self_improve.py --lessons | --feedback | --forget N|all     see / edit what it has been taught"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.util import safe_subprocess  # noqa: E402

safe_subprocess.install()
from backend.automation.self_improver import SelfImprover  # noqa: E402
from backend.intelligence.training import TrainingStore  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("request", nargs="*")
    p.add_argument("--approve", action="store_true")
    p.add_argument("--undo", action="store_true")
    p.add_argument("--lessons", action="store_true")
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--forget", metavar="N|all")
    a = p.parse_args()
    t = TrainingStore()
    if a.lessons:
        for i, r in enumerate(t.lessons(), 1):
            print(f"{i}. [{r['time']}] {r['text']}")
        return 0
    if a.feedback:
        for r in t.pending_feedback():
            print(f"[{r['time']}] {r['note']}")
        return 0
    if a.forget:
        print(f"forgot {t.forget(None if a.forget == 'all' else int(a.forget))}")
        return 0
    imp = SelfImprover()
    if a.approve:
        out = imp.approve()
    elif a.undo:
        out = imp.undo_last()
    else:
        req = " ".join(a.request) or t.improvement_request()
        if not req:
            print("Nothing to improve yet: give a request, or report problems first.")
            return 1
        print("Working in an isolated copy; every test must pass before anything is applied...", flush=True)
        out = imp.improve(req)
        if out.status in ("merged", "none") and not a.request:
            t.mark_handled()
    print(f"[{out.status}] {out.message}")
    if out.files:
        print("files:", ", ".join(out.files))
    return 0 if out.status in ("merged", "undone", "held", "none") else 1


if __name__ == "__main__":
    sys.exit(main())
