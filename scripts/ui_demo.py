#!/usr/bin/env python3
"""Run the dashboard against a scripted fake assistant (no mic, no Claude) to preview the UI.
Usage: .venv/bin/python scripts/ui_demo.py [--port 8765]   then open the printed URL."""
import argparse
import math
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.util import safe_subprocess  # noqa: E402

safe_subprocess.install()      # no fork(): avoids the libomp/PyTorch atfork crash on macOS
from backend.api.events import EventBus  # noqa: E402
from backend.api.server import create_app, serve, start_system_monitor  # noqa: E402


class Demo:
    def __init__(self, bus):
        self.bus, self.persona, self.muted = bus, "vicktor", False

    def say_as(self, text, persona=None):
        persona = persona or self.persona
        self.bus.emit("state", value="thinking"); time.sleep(0.7)
        self.bus.emit("reply", text=text, persona=persona)
        self.bus.emit("state", value="speaking"); time.sleep(min(4, 0.04 * len(text)))
        self.bus.emit("state", value="muted" if self.muted else "listening")

    def ui_set_persona(self, key):
        self.persona = key; self.bus.emit("persona", value=key)
        threading.Thread(target=self.say_as, args=("Doom is ready, Master Vishnu." if key == "doom" else "At your service, Master Vishnu.",), daemon=True).start()

    def ui_stop(self): self.bus.emit("pending", value=None); self.bus.emit("state", value="standby"); self.bus.emit("note", text="Emergency stop: everything cancelled.", level="warn")
    def ui_mute(self, m): self.muted = m; self.bus.emit("muted", value=m); self.bus.emit("state", value="muted" if m else "listening")
    def ui_confirm(self, ok):
        self.bus.emit("pending", value=None)
        self.bus.emit("action", kind="quit_app", describe="Close Notes", result="Closed Notes." if ok else "Cancelled.")
    def ui_text(self, t):
        self.bus.emit("heard", text=t, woke=True, speaker="owner", score=1.0, status="verified", accepted=True, typed=True)
        if "close" in t.lower():
            self.bus.emit("pending", value={"kind": "quit_app", "describe": "Close the app Notes", "expires": 15}); return
        threading.Thread(target=self.say_as, args=(f"You said: {t}. In the real assistant I would act on that, Master Vishnu.",), daemon=True).start()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); a = ap.parse_args()
    bus, d = EventBus(), None
    d = Demo(bus)
    token = "demo"
    bus.emit("devices", value={"mic": "EMEET OfficeCore M1A", "speaker": "EMEET OfficeCore M1A", "brain": "Claude subscription (Claude Code CLI)", "duplex": True})
    bus.emit("gate", value={"enabled": True, "profile": "owner", "threshold": 0.40})
    bus.emit("state", value="listening")
    bus.emit("heard", text="Vicktor, what time is it?", woke=True, speaker="owner", score=0.78, status="verified", accepted=True)
    bus.emit("reply", text="Certainly, Master Vishnu. It's 3:05 PM.", persona="vicktor")
    bus.emit("heard", text="Doom, explain how SQL injection works.", woke=True, speaker="owner", score=0.71, status="verified", accepted=True, persona="doom")
    bus.emit("reply", text="Doom shall explain. A web page builds a database query from your words. If the page pastes your words in unchecked, you can smuggle in your own commands.", persona="doom")
    for i, line in enumerate(["Marshall, you can't just say that.", "Stop with duck.", "It is incredible.", "Vicktor, you there?"]):
        bus.emit("heard", text=line, woke=i == 3, speaker="owner" if i in (1, 3) else None, score=0.53 if i in (1, 3) else 0.12,
                 status="verified" if i in (1, 3) else "unknown", accepted=False, reason="standby" if i in (1, 3) else "voice")
    bus.emit("heard", text="Hello Victor.", woke=True, speaker=None, score=0.37, status="uncertain", accepted=False, reason="voice")
    bus.emit("heard", text="Open Safari and take a screenshot.", woke=True, speaker="owner", score=0.66, status="verified", accepted=True)
    bus.emit("action", kind="open_app", describe="Open Safari", result="Opened Safari.")
    bus.emit("task", value={"status": "running", "text": "Fix the failing tests in vicktor"})
    serve(create_app(bus, d, token), a.port); start_system_monitor(bus, 1.5)

    def wave():                                           # fake mic level so the orb moves
        t = 0
        while True:
            t += 0.05; v = max(0, math.sin(t * 2.1) * math.sin(t * 0.7)) * 0.35
            bus.emit("level", v=v); time.sleep(0.07)
    threading.Thread(target=wave, daemon=True).start()
    print(f"Demo dashboard: http://127.0.0.1:{a.port}/?token={token}   (Ctrl+C to stop)")
    while True: time.sleep(1)


if __name__ == "__main__":
    main()
