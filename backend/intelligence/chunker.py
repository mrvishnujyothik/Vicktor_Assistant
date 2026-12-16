"""Cut a streaming answer into speakable pieces as early as is natural.

The first piece decides how long you wait in silence, so it may be short (a few words) or end at a comma;
later pieces are whole sentences so the voice keeps its rhythm."""
from __future__ import annotations

import re
from typing import Optional, Tuple

SENT_END = re.compile(r"[.!?]+[\"')\]]*\s+")
CLAUSE = re.compile(r"[,;:—–]\s+|\s-\s")
FIRST_MIN = 5            # chars: "Sure." / "Good day." can be spoken at once
LATER_MIN = 25           # chars: don't speak "Yes." / "Well." as separate pieces later on
FIRST_CLAUSE_AT = 18     # no sentence end yet, but a clause break after this many chars: speak up to it
FIRST_FORCE_AT = 100     # nothing at all by here: cut at a word boundary
LATER_FORCE_AT = 220     # a monster sentence: cut at a clause so the voice is not starved


def take(buf: str, first: bool) -> Optional[Tuple[str, str]]:
    """Return (piece, rest) if a piece is ready, else None."""
    m = SENT_END.search(buf)
    if m:
        piece = buf[:m.end()]
        if len(piece.strip()) >= (FIRST_MIN if first else LATER_MIN) or piece.rstrip().endswith(("?", "!")):
            return piece.strip(), buf[m.end():]
    limit = FIRST_CLAUSE_AT if first else LATER_FORCE_AT // 2
    for c in CLAUSE.finditer(buf):
        if c.end() >= limit and (m is None or c.end() < m.end()):
            return buf[:c.end()].strip(), buf[c.end():]
    if len(buf) >= (FIRST_FORCE_AT if first else LATER_FORCE_AT):
        cut = buf.rfind(" ", 0, FIRST_FORCE_AT if first else LATER_FORCE_AT)
        if cut > 20:
            return buf[:cut].strip(), buf[cut:].lstrip()
    return None
