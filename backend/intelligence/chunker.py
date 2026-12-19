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
MAX_ADDRESS_WORDS = 3    # a comma before this few words ending the sentence ("..., Master Vishnu.") is not a cut point
FIRST_FORCE_AT = 100    # nothing at all by here: cut at a word boundary
LATER_FORCE_AT = 220     # a monster sentence: cut at a clause so the voice is not starved


def _is_short_address(rest: str) -> bool:
    """True if what follows a comma is only a short name/address (<= 3 words) that ends the sentence,
    or may still turn out to be one because the sentence has not ended yet."""
    end = SENT_END.search(rest)
    tail = rest[:end.start()] if end else rest
    return len(tail.split()) <= MAX_ADDRESS_WORDS


def take(buf: str, first: bool) -> Optional[Tuple[str, str]]:
    """Return (piece, rest) if a piece is ready, else None."""
    m = SENT_END.search(buf)
    if m:
        piece = buf[:m.end()]
        if len(piece.strip()) >= (FIRST_MIN if first else LATER_MIN) or piece.rstrip().endswith(("?", "!")):
            out = piece.strip()
            gap = piece[len(piece.rstrip()):]
            if "\n" in gap:                                # the model ended this line on purpose (a list item, a paragraph):
                out += "\n\n" if gap.count("\n") > 1 else "\n"   # keep the break so the screen can show it as written
            return out, buf[m.end():]
    limit = FIRST_CLAUSE_AT if first else LATER_FORCE_AT // 2
    for c in CLAUSE.finditer(buf):
        if c.end() >= limit and (m is None or c.end() < m.end()):
            if _is_short_address(buf[c.end():]):
                continue
            return buf[:c.end()].strip(), buf[c.end():]
    if len(buf) >= (FIRST_FORCE_AT if first else LATER_FORCE_AT):
        cut = buf.rfind(" ", 0, FIRST_FORCE_AT if first else LATER_FORCE_AT)
        if cut > 20:
            return buf[:cut].strip(), buf[cut:].lstrip()
    return None
