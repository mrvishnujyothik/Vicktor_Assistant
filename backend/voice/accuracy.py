"""Scoring helpers for the recording accuracy test (word error rate with the spellings Vicktor treats as the same name)."""
from __future__ import annotations

import re
from typing import List

SAME = {"victor": "vicktor", "viktor": "vicktor", "victor's": "vicktor's"}


def words(text: str) -> List[str]:
    return [SAME.get(w, w) for w in re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split()]


def wer(ref: str, hyp: str) -> float:
    """Word error rate of `hyp` against the reference `ref`; every invented word counts as an error even when ref is empty."""
    r, h = words(ref), words(hyp)
    if not r:
        return float(len(h))
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def pct(values: List[float], q: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))] if v else 0.0
