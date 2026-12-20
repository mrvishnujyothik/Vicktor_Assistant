"""The human-only controls. The assistant cannot run, edit or loosen these (this file is on its never-edit list).
  scripts/daie.py status                      kill switch, safe mode, settings
  scripts/daie.py rollback                    revert the last deployed upgrade with plain git (works even if the assistant cannot start)
  scripts/daie.py kill [reason] | release     engage or release the kill switch
  scripts/daie.py safe-clear                  leave safe mode after you have fixed the cause
  scripts/daie.py set KEY VALUE               raise or change a limit (level, auto_develop, develop_per_day, ...)"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True)


def rollback(repo: Path, state: Path) -> int:
    try:
        log = json.loads((state / "log.json").read_text())
    except (OSError, ValueError):
        print("No upgrade history found, so there is nothing to roll back.")
        return 1
    merged = [e for e in log if e.get("status") == "merged" and not e.get("undone")]
    if not merged:
        print("There is no deployed upgrade to roll back.")
        return 1
    if git(repo, "status", "--porcelain", "--untracked-files=no").stdout.strip():
        print("You have uncommitted changes. Commit or stash them first; I will not touch them.")
        return 1
    entry = merged[-1]
    r = git(repo, "revert", "--no-edit", entry["sha"])
    if r.returncode != 0:
        git(repo, "revert", "--abort")
        print("The revert did not apply cleanly, so I left everything as it was. The tag daie-known-good-* marks the last good code.")
        return 1
    entry["undone"] = True
    (state / "log.json").write_text(json.dumps(log, indent=1))
    print(f"Rolled back: {entry.get('request', '')[:80]}. Restart the assistant.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(ROOT))
    ap.add_argument("--state", default="")
    ap.add_argument("cmd", choices=["status", "rollback", "kill", "release", "safe-clear", "set"])
    ap.add_argument("rest", nargs="*")
    a = ap.parse_args()
    repo = Path(a.repo)
    state = Path(a.state) if a.state else repo / "data" / "self_improve"
    if a.cmd == "rollback":
        return rollback(repo, state)
    from backend.policy.safemode import BootGuard, KillSwitch
    kill = KillSwitch(repo / "data" / "kill_switch")
    guard = BootGuard(repo / "data" / "boot_guard.json")
    if a.cmd == "kill":
        kill.engage(" ".join(a.rest) or "stopped by you")
        print("Kill switch on. Self-improvement is stopped until you run: scripts/daie.py release")
    elif a.cmd == "release":
        kill.release()
        print("Kill switch released.")
    elif a.cmd == "safe-clear":
        guard.clear()
        print("Safe mode cleared.")
    elif a.cmd == "set":
        from backend.system.daie_state import DEFAULTS, DaieSettings
        if len(a.rest) != 2 or a.rest[0] not in DEFAULTS:
            print("Usage: set KEY VALUE. Keys: " + ", ".join(DEFAULTS))
            return 2
        key, raw = a.rest
        kind = type(DEFAULTS[key])
        try:
            value = (raw.lower() in ("1", "true", "yes", "on")) if kind is bool else kind(raw)
        except ValueError:
            print(f"{key} needs a {kind.__name__}.")
            return 2
        print(DaieSettings(repo / "data" / "daie_settings.json").set(key, value) or f"{key} = {value}")
    else:
        from backend.system.daie_state import DaieSettings
        print("kill switch:", f"ON ({kill.reason()})" if kill.is_on() else "off")
        print("safe mode:", "ON" if guard.safe else "off")
        for k, v in DaieSettings(repo / "data" / "daie_settings.json").all().items():
            print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
