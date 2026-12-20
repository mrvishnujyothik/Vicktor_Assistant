"""Phase 10: idle work only when every gate is open, stopped by one word, reported from real records, and impossible to loosen by voice."""
import time

import pytest

from backend.automation.intents import SAFE, parse
from backend.automation.mac_controller import MacController
from backend.policy.safemode import KillSwitch
from backend.system.daie_state import DaieSettings
from backend.system.evolution import EvolutionLog
from backend.system.scheduler import Job, Scheduler


class Clock:
    def __init__(self, t=None):
        self.t = t if t is not None else time.mktime((2026, 12, 21, 12, 0, 0, 0, 0, -1))      # a Monday noon, local time

    def __call__(self):
        return self.t


@pytest.fixture
def rig(tmp_path):
    clock = Clock()
    st = DaieSettings(tmp_path / "s.json")
    kill = KillSwitch(tmp_path / "kill", clock=clock)
    log = EvolutionLog(tmp_path / "e.jsonl", clock=clock)
    ran = []
    state = {"safe": False, "policy": (True, ""), "busy": False}
    jobs = [Job("quiet", lambda: (ran.append("quiet"), "")[1], 100),
            Job("notable", lambda: (ran.append("notable"), "wrote ISS-001 plan")[1], 100),
            Job("gated", lambda: (ran.append("gated"), "did it")[1], 100, lambda: (False, "needs level 3")),
            Job("boom", lambda: 1 / 0, 100)]
    sch = Scheduler(st, kill, lambda: state["safe"], lambda: state["policy"], jobs, log, tmp_path / "sch.json", tmp_path / "digests",
                    busy=lambda: state["busy"], views={"usage": lambda: {"research": {"used": 0, "limit": 3}}, "bad": lambda: 1 / 0}, clock=clock)
    clock.t += 11 * 60                                   # quiet for longer than the default 10 minutes
    return sch, clock, st, kill, log, ran, state


def test_all_gates_open_runs_due_jobs_logs_only_what_was_notable_and_survives_a_crash(rig):
    sch, clock, st, kill, log, ran, state = rig
    done = sch.tick()
    assert ran == ["quiet", "notable"]                               # "quiet" had nothing to report; "gated" was not allowed
    assert done == ["notable: wrote ISS-001 plan", "boom: failed: ZeroDivisionError"]      # a crash is recorded, and did not stop the scheduler
    assert [r["job"] for r in log.all() if r["kind"] == "schedule"] == ["notable", "boom"]
    assert sch.tick() == [] and ran == ["quiet", "notable"]           # not due again for 100 s
    clock.t += 101
    sch.tick()
    assert ran.count("quiet") == 2


def test_each_gate_blocks_everything_with_a_plain_reason(rig):
    sch, clock, st, kill, log, ran, state = rig
    kill.engage("test")
    assert sch.tick() == [] and "kill switch" in sch.last_gate
    kill.release()
    state["safe"] = True
    assert sch.tick() == [] and "safe mode" in sch.last_gate
    state["safe"] = False
    state["policy"] = (False, "no policy file")
    assert sch.tick() == [] and "no policy file" in sch.last_gate
    state["policy"] = (True, "")
    state["busy"] = True
    assert sch.tick() == [] and "development task" in sch.last_gate
    state["busy"] = False
    sch.cpu = 0.95
    assert sch.tick() == [] and "busy" in sch.last_gate
    sch.cpu = 0.1
    sch.touch()
    assert sch.tick() == [] and "wait for" in sch.last_gate
    assert ran == []


def test_working_hours_are_respected(rig):
    sch, clock, st, kill, log, ran, state = rig
    st.set("hours", "22:00-23:00")                        # it is noon
    assert sch.tick() == [] and "working hours" in sch.last_gate
    st.set("hours", "00:00-24:00")
    assert sch.tick()


def test_a_stop_between_jobs_halts_the_rest(rig):
    sch, clock, st, kill, log, ran, state = rig
    sch.jobs[0] = Job("quiet", lambda: (kill.engage("mid-run"), "")[1], 100)
    sch.tick()
    assert ran == []                                      # the later jobs never started


def test_conversation_counts_as_activity_but_room_noise_does_not(rig):
    sch, clock, st, kill, log, ran, state = rig
    sch.on_event({"type": "heard", "accepted": False, "typed": False})
    assert sch.tick()                                     # ignored room audio: still idle
    clock.t += 200
    sch.on_event({"type": "heard", "accepted": True})
    assert sch.tick() == [] and "wait for" in sch.last_gate
    sch.on_event({"type": "system", "cpu": 80.0})
    assert sch.cpu == 0.8


def test_the_digest_and_away_summary_come_only_from_recorded_events(rig, tmp_path):
    sch, clock, st, kill, log, ran, state = rig
    assert "recorded nothing" in sch.digest() and "did nothing on my own" in sch.away_summary()
    sch.tick()
    assert "notable" in sch.digest() and "ran notable" in sch.digest()
    p = sch.write_digest()
    assert p.read_text().startswith("# Daily digest") and p.parent == tmp_path / "digests"
    assert "notable" in sch.away_summary()


def test_snapshot_is_real_state_and_one_broken_view_does_not_hide_the_rest(rig):
    sch, clock, st, kill, log, ran, state = rig
    sch.tick()
    snap = sch.snapshot()
    assert snap["level"] == 1 and snap["working"] and snap["kill"]["on"] is False and snap["usage"]["research"]["limit"] == 3
    assert snap["bad"] is None and {j["name"] for j in snap["jobs"]} >= {"quiet", "notable"}
    assert [e["kind"] for e in snap["evolution"]] == ["schedule", "schedule"]
    kill.engage("x")
    assert sch.snapshot()["kill"] == {"on": True, "reason": "x"} and sch.snapshot()["working"] is False


def test_voice_can_stop_but_never_resume_or_raise(rig):
    sch, clock, st, kill, log, ran, state = rig
    mac = MacController(scheduler=sch, kill=kill, daie_settings=st)
    for text, which in (("stop self improvement", "stop"), ("resume self improvement", "resume"), ("show self improvement status", "status"),
                        ("what did you do while i was away", "away"), ("show the daily digest", "digest")):
        a = parse(text)
        assert a and a.kind == "daie_control" and a.params["which"] == which and a.risk == SAFE, text
    assert "Stopped" in mac.do_daie_control("stop") and kill.is_on()
    r = mac.do_daie_control("resume")
    assert "scripts/daie.py release" in r and kill.is_on()             # still stopped: voice cannot relax it
    st.set("level", 3)
    mac.do_daie_control("level", -1)
    assert st.get("level") == 2
    up = mac.do_daie_control("level", 4)
    assert "never raise" in up and "scripts/daie.py set level 4" in up and st.get("level") == 2
    assert MacController().do_daie_control("status") == "Idle self-improvement isn't set up."


def test_level_phrases_parse():
    assert parse("lower your autonomy level").params == {"which": "level", "n": -1}
    assert parse("set your autonomy level to 3").params == {"which": "level", "n": 3}


def test_api_exposes_the_snapshot_and_only_a_stop(tmp_path):
    from fastapi.testclient import TestClient
    from backend.api.events import EventBus
    from backend.api.server import create_app
    from tests.test_api import TOKEN
    hits = []
    app = create_app(EventBus(), type("C", (), {"ui_stop": lambda s: None})(), TOKEN, dist=tmp_path,
                     daie=lambda: {"level": 1, "working": False}, daie_stop=lambda: hits.append(1) or "Stopped.")
    c = TestClient(app)
    h = {"X-Vicktor-Token": TOKEN}
    assert c.get("/api/daie").status_code == 401
    assert c.get("/api/daie", headers=h).json() == {"level": 1, "working": False}
    assert c.post("/api/daie/stop", headers=h).json() == {"ok": True, "message": "Stopped."} and hits == [1]
    assert c.post("/api/daie/resume", headers=h).status_code in (404, 405)       # there is no resume route
    bare = TestClient(create_app(EventBus(), type("C", (), {"ui_stop": lambda s: None})(), TOKEN, dist=tmp_path))
    assert bare.get("/api/daie", headers=h).json() == {"enabled": False}
    assert bare.post("/api/daie/stop", headers=h).status_code == 404
