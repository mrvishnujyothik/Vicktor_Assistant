"""Micro-benchmark run INSIDE the tree being evaluated (the evaluator sets cwd and PYTHONPATH to it).

Prints one JSON object: how long the code takes to import and how long it takes to parse a spoken command.
These are microbenchmarks of the code itself. They say nothing about live speech accuracy or Claude's speed."""
import importlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

FALLBACK = ["what time is it", "open safari", "set the volume to thirty", "take a screenshot", "show your backlog",
            "switch to doom", "take a note saying finish the api project", "stop"]


def phrases():
    out = []
    p = ROOT / "tests" / "regression" / "cases.jsonl"
    if p.exists():
        for ln in p.read_text().splitlines():
            try:
                c = json.loads(ln)
            except ValueError:
                continue
            if c.get("kind") == "intent" and c.get("text"):
                out.append(c["text"])
    return (out + FALLBACK)[:60]


def main() -> int:
    t0 = time.perf_counter()
    try:
        from backend.automation import intents
        importlib.import_module("backend.automation.mac_controller")      # the heaviest module on the command path
    except Exception as e:                                     # a broken import is a result, not a crash
        print(json.dumps({"error": f"import failed: {type(e).__name__}: {e}"[:300]}))
        return 0
    import_ms = (time.perf_counter() - t0) * 1000
    texts = phrases()
    runs = []
    for _ in range(7):                                         # median of 7 passes keeps one slow pass from deciding
        t = time.perf_counter()
        for s in texts:
            intents.parse(s)
        runs.append((time.perf_counter() - t) / len(texts) * 1e6)
    print(json.dumps({"import_ms": round(import_ms, 1), "intent_us": round(statistics.median(runs), 1),
                      "phrases": len(texts)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
