"""Measure a tree and (optionally) compare it with an earlier measurement.
  .venv/bin/python scripts/evaluate.py                       measure this repo, label "current"
  .venv/bin/python scripts/evaluate.py --path P --label L --against current
Never merges, deploys or edits anything; it only reads the tree and writes data/eval/<label>.json."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.system.evaluation import Evaluator  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(ROOT))
    ap.add_argument("--label", default="current")
    ap.add_argument("--against", default="")
    a = ap.parse_args()
    ev = Evaluator(ROOT, ROOT / "data" / "eval")
    after = ev.run(Path(a.path), a.label)
    print({k: v for k, v in after.items() if k not in ("path",)})
    if a.against:
        before = ev.load(a.against)
        if not before:
            print(f"No saved measurement called {a.against!r}.")
            return 2
        v = ev.compare(before, after)
        print(v.kind.upper(), "-", v.text())
        return 0 if v.kind == "no_regression" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
