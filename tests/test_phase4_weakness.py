"""Phase 4: every weakness rule has a case that must raise it and a control that must not, and the ranking is checked against harm, not volume."""
import json
import sqlite3

import pytest

from backend.api.metrics import Metrics
from backend.automation.intents import parse
from backend.automation.mac_controller import MacController
from backend.memory.hindsight_memory import HindsightMemory
from backend.memory.profile import OwnerProfile
from backend.memory.store import MemoryStore
from backend.system.backlog import Backlog, Issue
from backend.system.detector import Detector
from backend.system.insights import Insights
from backend.system.telemetry import Telemetry

NOW = 1_800_000_000.0


@pytest.fixture
def env(tmp_path):
    t = [NOW]
    clock = lambda: t[0]                                                            # noqa: E731
    tel = Telemetry(tmp_path / "t.db", session="s", clock=clock)
    mem = MemoryStore(tmp_path / "m.db")
    prof = OwnerProfile(tmp_path / "m.db", clock=clock)
    bl = Backlog(tmp_path / "b.json", clock=clock)
    d = Detector(tel, bl, memory=mem, profile=prof)
    return type("E", (), dict(t=t, tel=tel, mem=mem, prof=prof, bl=bl, d=d, tmp=tmp_path))


def heard(e, text, accepted=False, woke=False, score=0.6, status="verified", typed=False, quality="ok", dt=1.0):
    e.t[0] += dt
    e.tel.on_event({"type": "heard", "text": text, "accepted": accepted, "woke": woke, "speaker": "owner" if accepted else "unknown", "score": score,
                    "status": status, "typed": typed, "quality": quality})


def keys(issues):
    return {i.fingerprint for i in issues}


# ---- voice ---------------------------------------------------------------------------------------------
def test_misheard_names_are_found_and_normal_lines_are_not(env):
    for w in ("Hello Boom open safari", "Hey Vinter what time is it", "Okay Doomsday set a timer"):
        heard(env, w)
    assert "voice:names-misheard" in keys(env.d.run())
    i = env.bl.issues["voice:names-misheard"]
    assert "boom" in i.title and i.risk == 1 and "aliases" in i.proposed_solution


def test_names_rule_ignores_accepted_names_chatter_and_typed_lines(env):
    for w in ("Hello Victor what time is it", "Hello Dome open it", "Hello there my friend", "Hello world", "Hey Jarvis go"):
        heard(env, w)
    for _ in range(3):
        heard(env, "Hello Boom open safari", typed=True)
    assert "voice:names-misheard" not in keys(env.d.run())


def test_a_repeat_with_the_name_after_an_ignored_line_is_a_missed_activation(env):
    for k in range(3):
        heard(env, f"what is on my calendar number {k} tomorrow", score=0.55, dt=60)
        heard(env, f"Hello Vicktor what is on my calendar number {k} tomorrow", accepted=True, woke=True, dt=5)
    assert "voice:wake-retries" in keys(env.d.run())
    assert "repeat yourself" in env.bl.issues["voice:wake-retries"].title


def test_wake_retries_needs_the_same_words_soon_after_and_a_voice_that_matches(env):
    for k in range(4):
        heard(env, f"what is on my calendar number {k}", score=0.55, dt=60)                       # ignored, never repeated
        heard(env, "Hello Vicktor play some music please now", accepted=True, woke=True, dt=40)   # 40 s later and about something else
        heard(env, f"tv talk about weather {k} today", score=0.1, dt=60)                          # not your voice
        heard(env, f"Hello Vicktor tv talk about weather {k} today", accepted=True, woke=True, dt=5)
    assert "voice:wake-retries" not in keys(env.d.run())


def test_room_audio_is_information_not_a_fault(env):
    for k in range(70):
        heard(env, f"tv line {k}", score=0.05)
    for k in range(10):
        heard(env, f"Hello Vicktor number {k}", accepted=True, woke=True)
    (i,) = [x for x in env.d.run() if x.fingerprint == "voice:room-audio"]
    assert i.severity == "info" and i.impact == 0.0 and "not wrong actions" in i.proposed_solution
    quiet = Detector(Telemetry(env.tmp / "q.db", clock=lambda: NOW), Backlog(env.tmp / "q.json"))
    for k in range(60):
        quiet.t.on_event({"type": "heard", "text": f"line {k}", "accepted": True, "woke": True, "speaker": "owner", "score": 0.7, "status": "verified", "typed": False})
    assert quiet.run() == []


def test_interruptions_followed_by_silence_are_suspect_but_answered_ones_are_not(env):
    for _ in range(4):
        env.t[0] += 100
        env.tel.on_event({"type": "note", "text": "Interrupted: the rest of that reply was dropped.", "level": "info"})
    assert "voice:false-interruptions" in keys(env.d.run())
    ok = Detector(Telemetry(env.tmp / "o.db", clock=lambda: env.t[0]), Backlog(env.tmp / "o.json"))
    for _ in range(4):
        env.t[0] += 100
        ok.t.on_event({"type": "note", "text": "Interrupted: the rest of that reply was dropped.", "level": "info"})
        env.t[0] += 2
        ok.t.on_event({"type": "heard", "text": "stop, new question", "accepted": True, "woke": True, "speaker": "owner", "score": 0.7, "status": "verified", "typed": False})
    assert ok.run() == []


# ---- intelligence ----------------------------------------------------------------------------------------
def test_repeated_corrections_are_counted_with_their_share(env):
    for k in range(10):
        heard(env, f"open note number {k}", accepted=True, woke=True)
    for line in ("No, I said Safari", "That's not what I asked", "I meant the other one", "Wrong, the second one"):
        heard(env, line, accepted=True)
    (i,) = [x for x in env.d.run() if x.fingerprint == "intelligence:corrections"]
    assert "4 times" in i.title and i.impact == round(4 / 14, 2) and i.occurrences == 4
    few = Detector(Telemetry(env.tmp / "f.db", clock=lambda: NOW), Backlog(env.tmp / "f.json"))
    for k in range(30):
        few.t.on_event({"type": "heard", "text": f"plain request {k}", "accepted": True, "woke": True, "speaker": "owner", "score": 0.7, "status": "verified", "typed": False})
    few.t.on_event({"type": "heard", "text": "No, I said Safari", "accepted": True, "woke": False, "speaker": "owner", "score": 0.7, "status": "verified", "typed": False})
    assert "intelligence:corrections" not in keys(few.run())


def test_a_long_reply_said_three_times_is_flagged_but_a_short_one_is_not(env):
    for _ in range(3):
        env.tel.on_event({"type": "reply", "text": "Nothing needs deciding tonight, the plan will keep.", "persona": "vicktor"})
        env.tel.on_event({"type": "reply", "text": "Done.", "persona": "vicktor"})
    got = {i.fingerprint for i in env.d.run()}
    assert got == {"intelligence:repeated-replies"}


# ---- memory ---------------------------------------------------------------------------------------------------
def test_a_correction_right_after_a_recall_means_the_recall_was_wrong(env):
    for _ in range(2):
        env.t[0] += 60
        env.tel.on_event({"type": "action", "kind": "recall", "describe": "searching memory", "result": "Memory 3, note: VAPT lab is on Saturday."})
        env.t[0] += 5
        heard(env, "No, that's not what I asked", accepted=True)
    assert "memory:wrong-recall" in keys(env.d.run())


def test_near_duplicate_notes_are_found_and_different_notes_are_not(env):
    env.mem.add("Buy milk and eggs from the store", "note")
    env.mem.add("Buy milk and eggs from the store today", "note")
    env.mem.add("Finish the API project by Friday", "task")
    (i,) = [x for x in env.d.run() if x.fingerprint == "memory:duplicate-notes"]
    assert i.occurrences == 1 and "milk" in i.evidence[0] and i.risk == 2
    env2 = Detector(env.tel, Backlog(env.tmp / "b2.json"), memory=MemoryStore(env.tmp / "m2.db"))
    env2.memory.add("Buy milk and eggs from the store", "note"); env2.memory.add("Finish the API project by Friday", "task")
    assert "memory:duplicate-notes" not in keys(env2.run())


def test_old_open_tasks_and_unconfirmed_facts_are_marked_possibly_outdated(env):
    env.mem.add("Renew the domain name", "task")
    with sqlite3.connect(env.tmp / "m.db") as c:
        c.execute("UPDATE memories SET updated=?", (NOW - 40 * 86400,))
    env.prof.learn("my favorite editor is vim", "typed")
    env.t[0] += 400 * 86400
    (i,) = [x for x in env.d.run() if x.fingerprint == "memory:outdated"]
    assert i.occurrences == 2 and any("Renew the domain" in e for e in i.evidence) and any("favorite editor" in e for e in i.evidence)


def test_a_fact_that_keeps_changing_is_reported(env):
    for v in ("vim", "Cursor", "Zed"):
        env.prof.learn(f"my favorite editor is {v}", "typed")
    (i,) = [x for x in env.d.run() if x.fingerprint == "memory:conflicting-facts"]
    assert "vim -> Cursor -> Zed" in i.evidence[0]


# ---- execution ----------------------------------------------------------------------------------------------------
def test_unknown_app_names_and_repeated_actions(env):
    for name in ("nail", "metal", "vista"):
        env.t[0] += 300
        env.tel.on_event({"type": "action", "kind": "quit_app", "describe": f"quit {name}", "result": f"I couldn't find an app called {name}."})
    for _ in range(3):
        env.t[0] += 10
        env.tel.on_event({"type": "action", "kind": "volume", "describe": "volume 30", "result": "Volume 30."})
    got = keys(env.d.run())
    assert {"execution:unknown-apps", "execution:repeated-actions"} <= got
    assert "metal, nail, vista" in env.bl.issues["execution:unknown-apps"].evidence[0]


def test_spread_out_repeats_are_not_a_loop(env):
    for _ in range(3):
        env.t[0] += 600
        env.tel.on_event({"type": "action", "kind": "volume", "describe": "volume 30", "result": "Volume 30."})
    assert "execution:repeated-actions" not in keys(env.d.run())


# ---- performance ----------------------------------------------------------------------------------------------------
def test_each_stage_has_its_own_limits_and_a_fast_stage_raises_nothing(env):
    for v in [0.3] * 8 + [3.0, 3.5, 4.0, 4.2]:
        env.tel.record_latency("stt", v)                                              # median fine, 95th far over
    for v in [0.1] * 12:
        env.tel.record_latency("memory_recall", v)                                    # healthy
    got = env.d.run()
    assert keys(got) == {"performance:stt"}
    i = env.bl.issues["performance:stt"]
    assert i.occurrences == 4 and i.impact == round(4 / 12, 2) and "Measured only" in i.suspected_cause


def test_too_few_samples_never_raise_a_latency_issue(env):
    for v in (9.0, 9.0, 9.0):
        env.tel.record_latency("stt", v)
    assert env.d.run() == []


def test_errors_from_the_voice_pipeline_reach_the_detector_and_are_grouped(env):
    m = Metrics()
    m.event_sink = env.tel.record_signal
    for n in range(4):
        m.event("error", f"long-term memory request failed after {n} s")
    m.event("error", "something else")
    m.event("recovery", "audio device back")
    (i,) = [x for x in env.d.run() if x.fingerprint.startswith("performance:errors")]
    assert "failed after # s" in i.title and i.occurrences == 4
    assert m.errors and m.recoveries


def test_hindsight_recall_time_and_failures_are_measured(env):
    class Resp:
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return self.body
    m = Metrics()
    ok = HindsightMemory(env.mem, "http://127.0.0.1:1", opener=lambda req, timeout: Resp(json.dumps({"results": [{"text": "a fact"}]}).encode()), start_worker=False, metrics=m)
    assert ok.recall_facts("what do I like") == ["a fact"] and m.summary()["stages"]["memory_recall"]["n"] == 1
    def boom(req, timeout): raise OSError("down")
    bad = HindsightMemory(env.mem, "http://127.0.0.1:1", opener=boom, start_worker=False, metrics=m)
    assert bad.recall_facts("what do I like") == [] and len(m.errors) == 1


# ---- ranking and lifecycle -----------------------------------------------------------------------------------------------
def mk(fp, sev, occ, impact=0.0, cost=2, risk=0):
    return Issue(fp, "voice", fp, sev, ["e"], "c", "s", "b", cost=cost, occurrences=occ, impact=impact, risk=risk)


def test_800_harmless_events_never_outrank_20_harmful_ones_and_risk_lowers_priority():
    harmless, harmful = mk("a", "info", 800, cost=1), mk("b", "medium", 20, impact=0.5, cost=3)
    assert harmful.priority() > harmless.priority()
    assert mk("c", "high", 10, cost=2, risk=0).priority() > mk("d", "high", 10, cost=2, risk=3).priority()          # a risky fix ranks lower
    assert mk("e", "high", 10).priority() > mk("f", "medium", 10).priority() > mk("g", "low", 10).priority()
    assert mk("h", "high", 10, impact=0.9).priority() > mk("i", "high", 10, impact=0.1).priority()


def test_an_issue_that_stops_being_seen_stops_ranking_but_is_not_deleted_and_returns_when_seen_again(env):
    a = env.bl.upsert(mk("voice:a", "high", 5))
    env.bl.upsert(mk("voice:b", "medium", 5))
    c = env.bl.upsert(mk("voice:c", "medium", 5))
    env.bl.set_status(c.id, "investigating")
    assert env.bl.mark_unseen({"voice:b"}) == 1
    assert [i.fingerprint for i in env.bl.open_issues()] == ["voice:b", "voice:c"] and not a.current and "Not seen" in a.note
    assert "1 older one no longer seen" in env.bl.text()
    assert Backlog(env.bl.path).issues["voice:a"].current is False                       # and it survives a restart
    env.bl.upsert(mk("voice:a", "high", 6))
    assert a.current and len(env.bl.open_issues()) == 3


def test_a_whole_history_check_does_not_hide_anything(env):
    env.bl.upsert(mk("voice:old", "high", 5))
    env.d.run(since=0.0)
    assert env.bl.issues["voice:old"].current is True
    env.d.run(since=NOW - 3600)
    assert env.bl.issues["voice:old"].current is False


# ---- what it cannot see, and the voice interface ------------------------------------------------------------------------------
def test_the_blind_spots_are_listed_and_reachable_by_voice(env):
    ins = Insights(env.tel, env.bl, env.d, clock=lambda: env.t[0])
    out = ins.blind_spots_text()
    assert "5 things" in out and "Incorrect facts" in out and "Kannada" in out and "False wake-word" in out
    for q in ("what can't you measure about yourself", "what are your blind spots"):
        assert parse(q).kind == "performance" and parse(q).params == {"which": "blind"}
    assert "Kannada" in MacController(insights=ins).execute(parse("what are your blind spots"))


def test_reply_text_interruptions_and_errors_are_recorded_for_the_rules(env):
    env.tel.on_event({"type": "reply", "text": "A fine choice.", "persona": "vicktor"})
    env.tel.on_event({"type": "note", "text": "Interrupted: the rest of that reply was dropped.", "level": "info"})
    env.tel.on_event({"type": "note", "text": "Some other info line", "level": "info"})
    assert env.tel.events("reply")[0]["text"] == "A fine choice." and env.tel.count("interrupt") == 1 and env.tel.count("warning") == 0


def test_a_spoken_apostrophe_does_not_break_the_question(tmp_path):
    """The wake matcher turns "can't" into "can t" before the intents see it, so both spellings must route."""
    from tests.test_automation import H, build
    for q in ("what can't you measure about yourself", "what can t you measure about yourself", "what can't you do", "what can t you do"):
        a = parse(q)
        assert a is not None, q
    assert parse("what can't you do").kind == parse("what can t you do").kind == "capabilities"
    t = [0.0]
    a, spk, mac = build(tmp_path, t)
    h = H("Hello Vicktor, what can't you measure about yourself")
    a.handle(h)
    import time
    end = time.time() + 4
    while time.time() < end and not mac.done:
        time.sleep(0.05)
    assert mac.done == ["performance"]
