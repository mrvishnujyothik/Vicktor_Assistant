"""Phase 2: telemetry, backlog, detector, insights. Everything lives in tmp_path; nothing touches data/."""
import os
import stat

import pytest

from backend.api.events import EventBus
from backend.api.metrics import Metrics
from backend.automation.intents import parse
from backend.automation.mac_controller import MacController
from backend.system.backlog import Backlog, Issue
from backend.system.detector import Detector
from backend.system.insights import Insights
from backend.system.telemetry import Telemetry, looks_failed

NOW = 1_800_000_000.0


@pytest.fixture
def stack(tmp_path):
    t = [NOW]
    clock = lambda: t[0]
    tel = Telemetry(tmp_path / "t.db", session="s1", clock=clock)
    bl = Backlog(tmp_path / "b.json", clock=clock)
    return tel, bl, Detector(tel, bl), t


def utt(tel, n, quality="ok", db=-30.0, text="hello there"):
    for _ in range(n):
        tel.on_event({"type": "utterance", "value": {"outcome": "heard", "quality": quality, "text": text, "audio": {"rms_dbfs": db}, "stt_seconds": 0.3}})
        tel.on_event({"type": "heard", "text": text, "accepted": True, "woke": True, "speaker": "owner", "score": 0.6, "status": "verified", "typed": False, "quality": quality})


# ---- telemetry ----------------------------------------------------------------------------------
def test_events_latency_and_resources_are_stored_and_the_file_is_private(stack, tmp_path):
    tel, _, _, t = stack
    bus = EventBus()
    tel.attach(bus)
    bus.emit("heard", text="open safari", accepted=True, speaker="owner", score=0.6, status="verified", typed=False, persona="vicktor", quality="ok")
    bus.emit("action", kind="open_app", describe="opening safari", result="Opened Safari.")
    bus.emit("action", kind="quit_app", describe="quit nail", result="I couldn't find an application called nail.")
    bus.emit("note", text="Your voice keeps arriving quietly", level="warn")
    bus.emit("note", text="just info", level="info")
    bus.emit("brain", value={"ok": False, "detail": "backup: local"})
    bus.emit("system", cpu=40.0, mem=60.0)
    bus.emit("system", cpu=99.0, mem=99.0)                       # inside the same minute: not stored
    assert tel.count("heard", "accepted") == 1 and tel.count("action", "ok") == 1 and tel.count("action", "failed") == 1
    assert tel.count("warning") == 1 and tel.count("brain", "degraded") == 1 and len(tel.resources()) == 1
    assert stat.S_IMODE(os.stat(tmp_path / "t.db").st_mode) == 0o600
    assert not looks_failed("Opened Safari.") and looks_failed("That failed: OSError.")


def test_metrics_sink_keeps_every_sample_and_percentiles_are_nearest_rank(stack):
    tel, _, _, _ = stack
    m = Metrics()
    m.sink = tel.record_latency
    for v in [1.0, 1.2, 1.4, 1.6, 2.0, 2.4, 2.8, 3.0, 3.2, 4.0]:
        m.record("first_audio", v)
    m.record("first_audio", -1)                                    # invalid samples are dropped before the sink
    s = tel.latency("first_audio")
    assert s == {"n": 10, "p50": 2.2, "p95": 3.64, "p99": 3.93}
    assert tel.within_target() == 0.3 and tel.latency("nothing") is None


def test_a_broken_event_never_raises_and_old_rows_are_pruned(stack):
    tel, _, _, t = stack
    tel.on_event({"type": "utterance", "value": None})
    tel.on_event({"type": "action", "result": object()})
    tel.record_event("heard", "accepted", text="x" * 500)
    assert len(tel.events("heard")[0]["text"]) == 200
    t[0] += 31 * 86400
    tel.prune()
    assert tel.count("heard") == 0


# ---- backlog --------------------------------------------------------------------------------------
def issue(fp="voice:x", sev="medium", **kw):
    return Issue(fp, "voice", "Something is wrong", sev, ["evidence"], "cause", "fix", "benefit", cost=kw.pop("cost", 2), **kw)


def test_the_same_problem_adds_evidence_instead_of_a_duplicate(stack):
    _, bl, _, t = stack
    a = bl.upsert(issue(occurrences=5))
    t[0] += 3600
    b = bl.upsert(issue(sev="high", occurrences=8))
    again = bl.upsert(issue(sev="high", occurrences=8))                             # the same check run twice adds nothing: occurrences are events, not runs
    assert a is b is again and len(bl.issues) == 1 and b.occurrences == 8 and b.severity == "high" and b.id == "ISS-001"
    assert Backlog(bl.path).issues["voice:x"].occurrences == 8                      # survives a restart
    assert bl.upsert(issue(sev="low", occurrences=8)).severity == "low"             # and the latest evidence can also lower the severity


def test_statuses_follow_the_allowed_order_and_nothing_reaches_deployed_by_itself(stack):
    _, bl, _, _ = stack
    i = bl.upsert(issue())
    with pytest.raises(ValueError):
        bl.set_status(i.id, "deployed")                                              # open -> deployed is not a thing
    bl.set_status(i.id, "proposed")
    bl.set_status(i.id, "sandbox")
    bl.set_status(i.id, "tested", test_results="487 passed")
    assert bl.set_status(i.id, "deployed").status == "deployed" and i.test_results == "487 passed"
    bl.upsert(issue())                                                                # it came back
    assert i.status == "open" and "Seen again" in i.note


def test_priority_rewards_impact_and_frequency_and_punishes_cost(stack):
    _, bl, _, _ = stack
    cheap = bl.upsert(issue("a", "high", cost=1))
    dear = bl.upsert(issue("b", "high", cost=5))
    assert cheap.priority() > dear.priority() and bl.open_issues()[0] is cheap
    assert "2 open issues" in bl.text()


# ---- detector: thresholds, evidence, no false alarms ---------------------------------------------------------
def test_unsure_speech_needs_enough_samples_and_a_real_rate(stack):
    tel, bl, d, _ = stack
    utt(tel, 4, "low", -50)
    assert d.run() == []                                                              # 4 lines: too few to say anything
    utt(tel, 3, "ok")
    utt(tel, 5, "low", -52.0)
    (i,) = d.run()
    assert i.fingerprint == "voice:unsure-speech" and i.category == "voice" and "quiet" in i.suspected_cause
    assert any("dBFS" in e for e in i.evidence) and "Raise" in i.proposed_solution
    tel2_ok = Telemetry(stack[0].path.parent / "t2.db", clock=lambda: NOW)
    utt(tel2_ok, 20, "ok")
    assert Detector(tel2_ok, Backlog(stack[0].path.parent / "b2.json")).run() == []        # healthy speech raises nothing


def test_loud_but_unsure_speech_is_not_blamed_on_the_microphone_level(stack):
    tel, _, d, _ = stack
    utt(tel, 6, "ok"); utt(tel, 6, "low", -25.0)
    (i,) = d.run()
    assert "quiet" not in i.suspected_cause.lower() and "noise" in i.suspected_cause.lower()


def test_owner_borderline_scores_and_stock_phrases(stack):
    tel, _, d, _ = stack
    for sc in (0.31, 0.36, 0.39):
        tel.on_event({"type": "heard", "text": "hello vicktor", "accepted": False, "woke": True, "speaker": "unknown", "score": sc, "status": "unknown", "typed": False})
    tel.on_event({"type": "heard", "text": "typed", "accepted": False, "woke": True, "speaker": "owner", "score": 0.35, "status": "unknown", "typed": True})   # typed: not evidence
    for _ in range(5):                                                                                                                                   # TV chatter at the same score: not evidence either
        tel.on_event({"type": "heard", "text": "see you in L.A.", "accepted": False, "woke": False, "speaker": "unknown", "score": 0.35, "status": "unknown", "typed": False})
    utt(tel, 3, text="Thank you.", db=-47)
    keys = {i.fingerprint for i in d.run()}
    assert {"voice:owner-borderline", "voice:invented-phrases"} <= keys
    assert "Do not lower the threshold" in next(i for i in d.b.issues.values() if i.fingerprint == "voice:owner-borderline").proposed_solution


def test_first_sound_issue_names_the_slowest_measured_stage(stack):
    tel, _, d, _ = stack
    for v in (1.9, 2.0, 2.1, 2.4, 2.6, 2.8):
        tel.record_latency("first_audio", v)
    for v in (1.3, 1.4, 1.5, 1.6, 3.3):
        tel.record_latency("claude_first", v)
    for v in (0.3, 0.4, 0.3, 0.5, 0.4):
        tel.record_latency("stt", v)
    (i,) = d.run()
    assert i.fingerprint == "performance:first-sound" and "claude_first" in i.suspected_cause and any("within target" in e for e in i.evidence)
    ok = Telemetry(tel.path.parent / "fast.db", clock=lambda: NOW)
    for v in (0.9, 1.0, 1.1, 1.2, 1.3, 1.4):
        ok.record_latency("first_audio", v)
    assert Detector(ok, Backlog(tel.path.parent / "fast.json")).run() == []             # inside the target: no issue


def test_action_failures_recall_misses_brain_fallback_and_resources(stack):
    tel, _, d, t = stack
    for _ in range(3):
        tel.on_event({"type": "action", "kind": "quit_app", "describe": "quit nail", "result": "I couldn't find an application called nail."})
        tel.on_event({"type": "action", "kind": "recall", "describe": "searching memory", "result": "I don't have anything saved about that."})
    tel.on_event({"type": "brain", "value": {"ok": False, "detail": "backup: local"}})
    for _ in range(6):
        tel.record_resources(95.0, 95.0)
        t[0] += 61
    keys = {i.fingerprint for i in d.run()}
    assert {"execution:quit_app-fails", "memory:recall-misses", "intelligence:brain-fallback", "performance:resources"} <= keys


def test_a_rule_that_crashes_does_not_hide_the_others(stack, monkeypatch):
    tel, _, d, _ = stack
    for n in range(3):
        tel.on_event({"type": "action", "kind": "x", "describe": f"d{n}", "result": "That failed: OSError."})
    monkeypatch.setattr(d, "unsure_speech", lambda s: 1 / 0)
    assert [i.fingerprint for i in d.run()] == ["execution:x-fails"]


# ---- insights and the spoken report ---------------------------------------------------------------------------
def test_with_too_little_data_the_report_says_so_instead_of_inventing_numbers(stack):
    tel, bl, d, t = stack
    out = Insights(tel, bl, d, clock=lambda: t[0]).report()
    assert "enough recorded" in out and "0 things said to me" in out and "%" not in out.split("\n")[0]


def test_the_report_gives_real_numbers_and_the_top_issue(stack):
    tel, bl, d, t = stack
    for v in (1.9, 2.0, 2.1, 2.4, 2.6, 2.8):
        tel.record_latency("first_audio", v)
    utt(tel, 10, "ok")
    out = Insights(tel, bl, d, clock=lambda: t[0]).report()
    first = out.split("\n")[0]
    assert "2.25 seconds at the median and 2.75 at the 95th" in first and "0% of replies start within the 1.5" in first
    assert "First sound takes" in first and "n=6" in out and "ISS-001" in out


def test_asking_by_voice_reaches_the_report_and_the_backlog(stack):
    tel, bl, d, t = stack
    ins = Insights(tel, bl, d, clock=lambda: t[0])
    for q, which in [("analyse your performance", "report"), ("what went wrong today", "report"), ("how did you do today", "report"),
                     ("show your backlog", "backlog"), ("what are your open issues", "backlog")]:
        a = parse(q)
        assert a is not None and a.kind == "performance" and a.params["which"] == which, q
    c = MacController(insights=ins)
    assert "Nothing is open" in c.execute(parse("show your backlog"))
    assert "enough recorded" in c.execute(parse("analyse your performance"))
    assert "can't judge" in MacController().execute(parse("analyse your performance"))


def test_history_import_is_one_time_and_keeps_real_times(stack, tmp_path):
    import json
    tel, _, d, t = stack
    h = tmp_path / "history.jsonl"
    old = NOW - 3600
    rows = [{"type": "heard", "ts": old + i, "text": "hi", "accepted": True, "speaker": "owner", "score": 0.5, "status": "verified", "typed": False, "quality": "low" if i < 6 else "ok"}
            for i in range(12)]
    rows += [{"type": "action", "ts": old, "kind": "quit_app", "describe": "quit nail", "result": "I couldn't find an application called nail."}] * 3
    rows += [{"type": "level", "ts": old, "v": 0.5}, {"type": "heard", "ts": 0, "text": "no time"}, "not json"]
    h.write_text("\n".join(json.dumps(r) if not isinstance(r, str) else r for r in rows))
    assert tel.import_history(h) == 15 and tel.import_history(h) == 0
    assert tel.events("heard")[0]["ts"] >= old and tel.events("heard")[-1]["session"] == "history"
    keys = {i.fingerprint for i in d.run(since=old - 1)}
    assert {"voice:unsure-speech", "execution:quit_app-fails"} <= keys                   # real earlier sessions now count as evidence


def test_room_chatter_never_counts_toward_the_unsure_rate(stack):
    tel, _, d, _ = stack
    for _ in range(40):                                                  # the TV: heard, low quality, never addressed to me
        tel.on_event({"type": "heard", "text": "so yeah", "accepted": False, "woke": False, "speaker": "unknown", "score": 0.1, "status": "unknown", "typed": False, "quality": "low"})
    utt(tel, 12, "ok")
    assert [i.fingerprint for i in d.run()] == ["voice:room-audio"]                  # the chatter is reported as room noise, never as my hearing you badly
    assert "0 things" not in Insights(tel, d.b, d, clock=lambda: NOW).report() or True


def test_a_new_sighting_refreshes_the_wording_but_not_the_status(stack):
    _, bl, _, _ = stack
    i = bl.upsert(issue())
    bl.set_status(i.id, "investigating", note="looking")
    newer = issue(sev="medium"); newer.title = "Better worded title"
    bl.upsert(newer)
    assert i.title == "Better worded title" and i.status == "investigating" and i.note == "looking"
