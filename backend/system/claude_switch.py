"""The one switch that keeps every part of the program away from Claude.

`scripts/assistant.py --local` (or VICKTOR_LOCAL_ONLY=1) turns it on. While it is on, no Claude process is started by anything here:
not the voice replies, not Claude Code tasks, not the self-improver, not research. The local model on this Mac answers instead."""
import os


class ClaudeOff(RuntimeError):
    pass


def local_only() -> bool:
    return os.environ.get("VICKTOR_LOCAL_ONLY") == "1"


def guard() -> None:
    """Call right before starting any Claude process."""
    if local_only():
        raise ClaudeOff("Claude is switched off (local-only mode).")
