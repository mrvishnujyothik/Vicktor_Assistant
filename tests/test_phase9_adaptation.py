"""Phase 9: one setting, small bounded steps, evidence in, audit out, undoable, and judged afterwards."""
import json

import pytest

from backend.automation.intents import CONFIRM, SAFE, parse
from backend.automation.mac_controller import MacController
from backend.system.adaptation import Adapter, Proposal
from backend.system.daie_state import DaieSettings
from backend.system.evolution import EvolutionLog
from backend.system.telemetry import Telemetry


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def rig(tmp_path):
    clock = Clock()
    tel = Telemetry(tmp_path / "t.db", clock=clock)
    st = DaieSettings(tmp_path / "s.json")
    log = EvolutionLog(tmp_path / "e.jsonl", clock=clock)
    ad = Adapter(tel, st, log, tmp_path / "a.json", clock=clock)
    return ad, tel, st, log, clock


def holds(tel, clock, flushed, merged=0, late=0):
    """flushed holds, `late` of which were followed by the user carrying on within 4 s without the wake word."""
    for i in range(flushed):
        clock.t += 30
        tel.record_event("hold", "flushed", window=1.0)
        if i < late:
            clock.t += 2
            tel.record_event("heard", "accepted", text="and the rest of my thought", woke=False, typed=False)
    for _ in range(merged):
        clock.t += 30
        tel.record_event("hold", "merged", window=1.0)


def test_nothing_is_proposed_without_enough_evidence(rig):
    ad, tel, st, log, clock = rig
    holds(tel, clock, 4, late=4)
    assert ad.propose() is None and "need 10" in ad.explain()


def test_late_continuations_propose_a_longer_wait_by_one_step(rig):
    ad, tel, st, log, clock = rig
    holds(tel, clock, 12, late=5)
    p = ad.propose()
    assert p and (p.key, p.old, p.new) == ("merge_window_s", 1.0, 1.3) and "5 of 12" in p.why
    assert "reversible" in ad.explain()


def test_unused_waiting_proposes_a_shorter_wait(rig):
    ad, tel, st, log, clock = rig
    holds(tel, clock, 15, merged=0, late=0)
    p = ad.propose()
    assert p and p.new == 0.8 and "mostly delay" in p.why


def test_a_healthy_window_proposes_nothing(rig):
    ad, tel, st, log, clock = rig
    holds(tel, clock, 12, merged=30, late=0)
    assert ad.propose() is None and "looks fine" in ad.explain()


def test_applying_changes_the_overlay_logs_the_evidence_and_updates_the_live_assistant(rig):
    ad, tel, st, log, clock = rig
    seen = []
    ad.live = lambda k, v: seen.append((k, v))
    holds(tel, clock, 12, late=5)
    assert ad.apply().startswith("Adjusted merge_window_s from 1.0 to 1.3")
    assert ad.overlay() == {"merge_window_s": 1.3} and seen == [("merge_window_s", 1.3)]
    rec = log.last("adapt")
    assert rec["evidence"]["late"] == 5 and "merge_window_s" in rec["title"]
    assert ad.propose() is None                       # evidence restarts after a change


def test_it_refuses_anything_outside_the_one_allowed_setting_and_the_bounds(rig):
    ad, *_ = rig
    for key in ("speaker_threshold", "wake_word", "level", "policy_path"):
        assert "not something I am allowed" in ad.apply(Proposal(key, 0.4, 0.3, "x", {}))
    assert "outside the safe limits" in ad.apply(Proposal("merge_window_s", 1.0, 5.0, "x", {}))        # past the bound
    assert "outside the safe limits" in ad.apply(Proposal("merge_window_s", 1.0, 1.8, "x", {}))        # more than one step
    assert ad.overlay() == {}


def test_unattended_adjustment_needs_level_two_and_the_switch(rig):
    ad, tel, st, log, clock = rig
    holds(tel, clock, 12, late=5)
    assert "Unattended" in ad.apply(user_initiated=False)
    st.set("level", 2)
    st.set("auto_adapt", True)
    assert ad.apply(user_initiated=False).startswith("Adjusted")


def test_undo_restores_the_old_value_and_is_logged(rig):
    ad, tel, st, log, clock = rig
    holds(tel, clock, 12, late=5)
    ad.apply()
    assert ad.undo().startswith("Undone") and ad.overlay() == {}
    assert log.last("adapt_revert")["reason"] == "you asked"
    assert ad.undo() == "There is no adjustment to undo."


def test_review_reverts_a_change_that_made_things_worse(rig):
    ad, tel, st, log, clock = rig
    holds(tel, clock, 12, late=3)                     # 25% late before
    ad.apply()
    holds(tel, clock, 12, late=9)                     # 75% late afterwards
    out = ad.review()
    assert out and "made things worse" in out[0] and ad.overlay() == {}
    assert "made things worse" in log.last("adapt_revert")["reason"]


def test_review_keeps_a_change_that_did_not_hurt_and_waits_for_enough_data(rig):
    ad, tel, st, log, clock = rig
    holds(tel, clock, 12, late=4)
    ad.apply()
    holds(tel, clock, 4, late=0)
    assert ad.review() == [] and ad.overlay()          # too little new evidence: no judgement yet
    holds(tel, clock, 10, merged=20, late=0)
    out = ad.review()
    assert out and out[0].startswith("Kept") and ad.overlay() == {"merge_window_s": 1.3}
    assert ad.review() == []                           # judged once


def test_review_reverts_when_the_first_sound_got_slower(rig):
    ad, tel, st, log, clock = rig
    for _ in range(6):
        tel.record_latency("first_audio", 1.0)
    holds(tel, clock, 12, late=4)
    ad.apply()
    clock.t += 10
    for _ in range(6):
        tel.record_latency("first_audio", 2.0)
    holds(tel, clock, 12, late=0)
    out = ad.review()
    assert out and "first sound slowed" in out[0]


def test_the_assistant_emits_hold_events_that_telemetry_stores(rig):
    ad, tel, st, log, clock = rig
    tel.on_event({"type": "hold", "outcome": "flushed", "window": 1.0})
    tel.on_event({"type": "hold", "outcome": "merged", "window": 1.0})
    assert tel.count("hold", "flushed") == 1 and tel.count("hold", "merged") == 1


def test_voice_phrases_and_controller(rig):
    ad, tel, st, log, clock = rig
    for text, which, risk in (("what would you adjust", "show", SAFE), ("apply the adjustment", "apply", CONFIRM),
                              ("undo the last adjustment", "undo", CONFIRM)):
        a = parse(text)
        assert a and a.kind == "daie_adapt" and a.params["which"] == which and a.risk == risk, text
    holds(tel, clock, 12, late=5)
    mac = MacController(adapter=ad)
    assert "Proposal:" in mac.do_daie_adapt("show")
    assert mac.do_daie_adapt("apply").startswith("Adjusted") and mac.do_daie_adapt("undo").startswith("Undone")
    assert MacController().do_daie_adapt("show") == "Self-adjustment isn't set up."


def test_a_corrupt_state_file_means_defaults_not_a_crash(rig, tmp_path):
    ad, *_ = rig
    (tmp_path / "a.json").write_text("{not json")
    assert ad.overlay() == {} and ad.current("merge_window_s") == 1.0
    json.dumps(ad.explain())
