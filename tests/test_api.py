import json
import threading

import pytest
from fastapi.testclient import TestClient

from backend.api.events import EventBus
from backend.api.server import create_app

TOKEN = "t0k3n-for-tests"


class Ctl:
    def __init__(self): self.calls = []
    def ui_set_persona(self, k): self.calls.append(("persona", k))
    def ui_stop(self): self.calls.append(("stop",))
    def ui_mute(self, m): self.calls.append(("mute", m))
    def ui_confirm(self, ok): self.calls.append(("confirm", ok))
    def ui_text(self, t): self.calls.append(("text", t))


@pytest.fixture
def env(tmp_path):
    (tmp_path / "index.html").write_text("<html>ui</html>")
    bus, ctl = EventBus(), Ctl()
    return TestClient(create_app(bus, ctl, TOKEN, dist=tmp_path)), bus, ctl


H = {"X-Vicktor-Token": TOKEN}


def test_event_bus_state_history_and_level_throttle():
    bus, seen = EventBus(keep=3), []
    unsub = bus.subscribe(seen.append)
    for i in range(5):
        bus.emit("heard", text=str(i))
    assert [e["text"] for e in bus.snapshot()["history"]] == ["2", "3", "4"]       # ring buffer
    bus.emit("state", value="speaking"); bus.emit("persona", value="doom")
    snap = bus.snapshot()["state"]
    assert snap["state"] == "speaking" and snap["persona"] == "doom"
    n = len(seen)
    for _ in range(20):
        bus.emit("level", v=0.5)
    assert len(seen) - n <= 2 and all(e["type"] != "level" for e in bus.snapshot()["history"])
    unsub(); bus.emit("heard", text="x"); assert seen[-1]["type"] != "heard" or seen[-1]["text"] != "x"


def test_api_requires_token(env):
    c, _, ctl = env
    assert c.get("/api/snapshot").status_code == 401
    assert c.get("/api/snapshot", headers={"X-Vicktor-Token": "wrong"}).status_code == 401
    assert c.post("/api/stop").status_code == 401 and ctl.calls == []
    assert c.get("/api/snapshot", headers=H).status_code == 200


def test_api_rejects_foreign_web_pages(env):
    c, _, ctl = env
    r = c.post("/api/say", headers={**H, "Origin": "https://evil.example"}, json={"text": "open safari"})
    assert r.status_code == 403 and ctl.calls == []                                # DNS-rebinding / CSRF guard
    r = c.post("/api/say", headers={**H, "Origin": "http://127.0.0.1:8765", "Host": "127.0.0.1:8765"}, json={"text": "hi"})
    assert r.status_code == 200 and ctl.calls == [("text", "hi")]


def test_controls_reach_the_assistant_and_validate(env):
    c, _, ctl = env
    assert c.post("/api/persona", headers=H, json={"key": "doom"}).status_code == 200
    assert c.post("/api/persona", headers=H, json={"key": "thanos"}).status_code == 422
    assert c.post("/api/mute", headers=H, json={"muted": True}).status_code == 200
    assert c.post("/api/confirm", headers=H, json={"ok": False}).status_code == 200
    assert c.post("/api/stop", headers=H).status_code == 200
    assert c.post("/api/say", headers=H, json={"text": "   "}).status_code == 422
    assert c.post("/api/say", headers=H, json={"text": "x" * 601}).status_code == 422
    assert ctl.calls == [("persona", "doom"), ("mute", True), ("confirm", False), ("stop",)]


def test_websocket_auth_snapshot_and_live_events(env):
    c, bus, _ = env
    with c.websocket_connect("/ws?token=bad") as bad:               # real close code, so the page can explain itself
        with pytest.raises(Exception) as info:
            bad.receive_text()
        assert getattr(info.value, "code", None) == 4401
    bus.emit("heard", text="earlier")
    with c.websocket_connect(f"/ws?token={TOKEN}") as ws:
        snap = json.loads(ws.receive_text())
        assert snap["type"] == "snapshot" and snap["history"][-1]["text"] == "earlier"
        threading.Timer(0.1, lambda: bus.emit("reply", text="hello", persona="vicktor")).start()
        ev = json.loads(ws.receive_text())
        assert ev["type"] == "reply" and ev["text"] == "hello"


def test_serves_ui_index(env):
    c, _, _ = env
    assert "ui" in c.get("/").text


def test_health_needs_no_token_and_reports_version(env):
    c, _, _ = env
    r = c.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True and "version" in r.json() and "started" in r.json()
    assert c.get("/api/snapshot").status_code == 401            # ...but nothing else is open


def test_token_is_stable_across_restarts_and_private(tmp_path):
    from backend.api.token import load_or_create
    f = tmp_path / "data" / "ui_token"
    t1 = load_or_create(f)
    assert len(t1) >= 20 and load_or_create(f) == t1
    assert oct(f.stat().st_mode & 0o777) == "0o600"
    f.write_text("short")
    assert load_or_create(f) != "short"                          # a damaged file is replaced


def test_history_survives_a_restart(tmp_path):
    path = tmp_path / "h.jsonl"
    b1 = EventBus(persist=path)
    b1.emit("heard", text="hello"); b1.emit("reply", text="hi there", persona="vicktor"); b1.emit("level", v=0.5)
    b2 = EventBus(persist=path)                                  # fresh process, same file
    assert [e["text"] for e in b2.snapshot()["history"]] == ["hello", "hi there"]
    assert oct(path.stat().st_mode & 0o777) == "0o600"
