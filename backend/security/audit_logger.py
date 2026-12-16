"""Append-only JSONL audit trail of every automation the assistant performs or refuses."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / "data" / "audit.log"


class AuditLog:
    def __init__(self, path: Path = DEFAULT):
        self.path = Path(path)

    def write(self, event: str, **fields) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields}
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)       # owner-only: it holds what you said
        with os.fdopen(fd, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        try:
            os.chmod(self.path, 0o600)                                                # tighten a log created by an older version
        except OSError:
            pass
