"""Encryption key for local voice-profile data. Key lives in the macOS Keychain
(fallback: a 0600 key file in data/) — never alongside the encrypted profile in plain view."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from cryptography.fernet import Fernet

SERVICE, ACCOUNT = "vicktor-ai", "profile-key"
DATA = Path(__file__).resolve().parents[2] / "data"


def _keychain_get() -> str | None:
    r = subprocess.run(["security", "find-generic-password", "-s", SERVICE, "-a", ACCOUNT, "-w"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def _keychain_set(key: str) -> bool:
    r = subprocess.run(["security", "add-generic-password", "-U", "-s", SERVICE, "-a", ACCOUNT, "-w", key],
                       capture_output=True, text=True)
    return r.returncode == 0


def get_fernet(data_dir: Path = DATA, use_keychain: bool = True) -> Fernet:
    if use_keychain:
        k = _keychain_get()
        if k:
            return Fernet(k.encode())
    keyfile = data_dir / "profile.key"
    if keyfile.exists():
        return Fernet(keyfile.read_bytes())
    key = Fernet.generate_key()
    if use_keychain and _keychain_set(key.decode()):
        return Fernet(key)
    data_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    return Fernet(key)
