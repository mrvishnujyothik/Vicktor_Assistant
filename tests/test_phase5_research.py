"""Phase 5: plans are proposals read from the code; they are honest about their source and never change anything."""
import json

import pytest

from backend.automation.intents import parse
from backend.automation.mac_controller import MacController
from backend.policy.safemode import BootGuard, KillSwitch
from backend.system.backlog import Backlog, Issue
from backend.system.daie_state import DaieSettings, Usage
from backend.system.evolution import EvolutionLog
from backend.system.research import Researcher, _json_object


def issue(b, title="48% of what you say is unsure", fp="voice:unsure"):
    return b.upsert(Issue(fp, "voice", title, "high", ["46 of 96 lines unsure"], "quiet mic", "raise the input gain", "fewer unsure lines", cost=2))


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "backend" / "voice").mkdir(parents=True)
    (r / "backend" / "voice" / "speech_to_text.py").write_text("x = 1\n")
    (r / "backend" / "voice" / "assistant.py").write_text("y = 1\n")
    (r / "backend" / "policy").mkdir()
    (r / "backend" / "policy" / "gateway.py").write_text("z = 1\n")
    return r


GOOD = json.dumps({"options": [
    {"title": "Normalise quiet audio", "approach": "Boost level before recognition.", "files": ["backend/voice/speech_to_text.py", "backend/nope.py"],
     "tradeoff": "more noise", "risk": 1, "cost": 2, "tests": ["test_gain"]},
    {"title": "Touch the gateway", "approach": "bad", "files": ["backend/policy/gateway.py"], "risk": 3, "cost": 1, "tests": []},
    {"title": "Edit the assistant", "approach": "Tune thresholds.", "files": ["backend/voice/assistant.py"], "risk": 2, "cost": 3, "tests": []}],
    "recommended": 0, "why": "cheapest"})


def make(tmp_path, repo, ask, **kw):
    b = Backlog(tmp_path / "b.json")
    issue(b)
    ev = EvolutionLog(tmp_path / "evo.jsonl")
    settings = DaieSettings(tmp_path / "s.json")
    r = Researcher(b, repo, tmp_path / "plans", ask=ask, evolution=ev, usage=Usage(tmp_path / "u.json", settings), settings=settings, **kw)
    return b, ev, r


def test_a_researched_plan_keeps_real_files_and_drops_the_safety_ones(tmp_path, repo):
    b, ev, r = make(tmp_path, repo, lambda p, cwd: GOOD)
    plan = r.plan()
    assert plan.source == "claude" and plan.issue_id == "ISS-001"
    titles = [o.title for o in plan.options]
    assert "Touch the gateway" not in titles                       # a plan needing the policy folder is dropped outright
    assert plan.options[0].files == ["backend/voice/speech_to_text.py"]       # the invented path was removed
    assert [o for o in plan.options if o.title == "Edit the assistant"][0].needs_approval          # protected file: deploy needs approval
    assert b.issues["voice:unsure"].status == "proposed"
    assert ev.recent(1)[0]["kind"] == "plan"


def test_when_claude_fails_the_plan_says_it_is_not_researched(tmp_path, repo):
    b, ev, r = make(tmp_path, repo, lambda p, cwd: None)
    plan = r.plan()
    assert plan.source == "backlog" and "couldn't get researched options" in plan.note
    assert "not researched" in plan.text()
    assert "Nothing has been changed" in plan.text()


def test_the_daily_research_limit_is_enforced(tmp_path, repo):
    calls = []
    b, ev, r = make(tmp_path, repo, lambda p, cwd: calls.append(1) or GOOD)
    for _ in range(3):
        r.plan("ISS-001")
    r.plan("ISS-001")                                              # fourth: limit is 3 a day
    assert len(calls) == 3
    assert r.all()[-1].source == "backlog" and "limit" in r.all()[-1].note


def test_a_free_topic_is_planned_without_an_issue(tmp_path, repo):
    b, ev, r = make(tmp_path, repo, lambda p, cwd: GOOD)
    plan = r.plan(topic="a better speech recognition engine")
    assert plan.issue_id == "" and "speech recognition" in plan.topic


def test_json_is_found_inside_chatter_and_bad_json_is_ignored():
    assert _json_object('Sure! {"options": []} hope that helps')["options"] == []
    assert _json_object("no json here") is None
    assert _json_object('{"a": ') is None


def test_the_prompt_never_asks_for_edits_or_the_web_by_default(tmp_path, repo):
    from backend.system.research import READ_ONLY, SYSTEM
    assert set(READ_ONLY) == {"Read", "Glob", "Grep"}
    assert "Do not change anything" in SYSTEM and "weakening a security" in SYSTEM


def test_voice_commands_route_to_research_plans_and_history():
    assert parse("investigate a better speech recognition engine").kind == "daie_research"
    assert parse("find out why your responses are inaccurate").kind == "performance"        # diagnosis from the recorded data, not new research
    assert parse("investigate why your memory forgets things").kind == "daie_research"
    assert parse("show your plans").kind == "daie_plans"
    assert parse("show me what you have improved").kind == "daie_history"
    assert parse("show your complete evolution history").kind == "daie_history"
    assert parse("research iss-001").params["ref"] == "iss-001"
    assert parse("find a better pizza place") is None or parse("find a better pizza place").kind != "daie_research"


def test_the_controller_answers_from_the_plan_store_and_history(tmp_path, repo):
    b, ev, r = make(tmp_path, repo, lambda p, cwd: GOOD)
    mac = MacController(researcher=r, evolution=ev)
    assert "haven't written any" in mac.execute(parse("show your plans"))
    out = mac.execute(parse("research iss-001"))
    assert "Plan PLAN-001" in out and "Nothing has been changed" in out
    assert "PLAN-001" in mac.execute(parse("show your plans"))
    assert "[plan]" in mac.execute(parse("show your evolution history"))
    assert "no history" in MacController(evolution=EvolutionLog(tmp_path / "e2.jsonl")).execute(parse("show your evolution history"))


def test_the_evolution_log_only_ever_grows(tmp_path):
    ev = EvolutionLog(tmp_path / "e.jsonl")
    a = ev.add("note", "one")
    b = ev.add("note", "two")
    assert (a["id"], b["id"]) == ("E-0001", "E-0002")
    assert [r["title"] for r in ev.all()] == ["one", "two"]
    with pytest.raises(AssertionError):
        ev.add("invented", "x")


def test_settings_can_be_tightened_by_voice_but_not_loosened(tmp_path):
    s = DaieSettings(tmp_path / "s.json")
    assert s.get("level") == 1
    assert "can't raise" in s.tighten("level", 3)
    assert s.get("level") == 1
    assert s.set("level", 3) == "ok" and s.get("level") == 3          # by hand, via the CLI path
    assert s.tighten("level", 2) == "Done." and s.get("level") == 2   # lowering is always allowed
    assert "can't raise" in s.tighten("research_per_day", 50)
    assert s.get("research_per_day") == 3


def test_the_kill_switch_and_boot_guard(tmp_path):
    k = KillSwitch(tmp_path / "k")
    assert not k.is_on()
    k.engage("test")
    assert k.is_on() and k.reason() == "test"
    k.release()
    assert not k.is_on()
    g = BootGuard(tmp_path / "g.json", limit=3)
    assert [g.begin(register_exit=False) for _ in range(3)] == [False, False, True]     # third unhealthy start in a row = safe mode
    g.healthy()
    assert BootGuard(tmp_path / "g.json", limit=3).begin(register_exit=False) is True    # a lucky boot does not clear safe mode
    g.clear()
    assert BootGuard(tmp_path / "g.json", limit=3).begin(register_exit=False) is False
