import json

from backend.automation.intents import parse
from backend.automation.mac_controller import MacController
from backend.system.capabilities import Capability, Registry, default_capabilities


def reg(tmp_path, caps=None, clock=lambda: 1_800_000_000.0, measurements=None):
    return Registry(caps or default_capabilities(tmp_path, {}, extra={"claude": lambda: (True, ""), "ollama": lambda: (False, "Ollama isn't running"),
                                                                       "hindsight": lambda: (True, ""), "boundaries": lambda: (False, "no policy"),
                                                                       "self_improve": lambda: (False, "no policy"), "voice_id": lambda: (True, "")}),
                    tmp_path / "caps.json", clock=clock, measurements=measurements)


def test_a_failed_probe_is_never_reported_as_available(tmp_path):
    st = {s.cap.key: s for s in reg(tmp_path).evaluate()}
    assert st["brain_local"].status == "unavailable" and "Ollama" in st["brain_local"].reason
    assert st["boundaries"].status == "unavailable" and st["self_improve"].status == "unavailable"
    assert st["brain_claude"].status == "available" and st["voice_id"].status == "experimental"    # a passing probe cannot exceed the declared ceiling


def test_planned_and_unavailable_are_never_promoted_by_a_probe(tmp_path):
    caps = [Capability("x", "X thing", "d", "none", "planned", probe=lambda: (True, "")), Capability("k", "Kannada", "d", "none", "unavailable", probe=lambda: (True, ""))]
    assert [s.status for s in reg(tmp_path, caps).evaluate()] == ["planned", "unavailable"]


def test_kannada_is_honestly_unavailable_and_gmail_is_planned(tmp_path):
    st = {s.cap.key: s for s in reg(tmp_path).evaluate()}
    assert st["stt_kn"].status == "unavailable" and "English-only" in st["stt_kn"].cap.limitations
    assert st["email"].status == "planned" and st["github_ops"].status == "planned" and st["social"].status == "planned"


def test_last_successful_test_is_recorded_and_kept_when_a_check_later_fails(tmp_path):
    ok = {"v": True}
    caps = [Capability("c", "Thing", "d", "impl", "available", probe=lambda: (ok["v"], "broke"))]
    t = [1_800_000_000.0]
    r = Registry(caps, tmp_path / "s.json", clock=lambda: t[0])
    assert r.evaluate()[0].last_ok.startswith("2027")
    ok["v"] = False
    t[0] += 86400 * 30
    s = r.evaluate()[0]
    assert s.status == "unavailable" and s.last_ok.startswith("2027-01") and "broke" in s.reason     # still shows when it last worked
    assert json.loads((tmp_path / "s.json").read_text())["c"]


def test_a_probe_that_crashes_counts_as_failed(tmp_path):
    def boom():
        raise RuntimeError("x")
    assert reg(tmp_path, [Capability("c", "Thing", "d", "i", "available", probe=boom)]).evaluate()[0].status == "unavailable"


def test_measurements_only_appear_when_a_real_source_supplies_them(tmp_path):
    r = reg(tmp_path, measurements=lambda: {"brain_claude": "first words median 1.3 s"})
    st = {s.cap.key: s for s in r.evaluate()}
    assert st["brain_claude"].measurement == "first words median 1.3 s" and st["tts"].measurement == ""


def test_summary_limits_and_prompt_note_are_consistent(tmp_path):
    r = reg(tmp_path)
    s = r.summary()
    assert "reliably" in s and "Not working right now" in s and "Not built yet" in s and "kannada" in s.lower()
    lim = r.limitations()
    assert "Kannada" in lim and "unavailable" in lim
    note = r.prompt_block()
    assert "you really can" in note and "kannada" in note.lower().split("you cannot")[1] and "not sure" in note


def test_capability_questions_are_understood_and_answered_from_the_registry(tmp_path):
    for q, which in [("what can you do", "all"), ("what are your capabilities", "all"), ("what are your limitations", "limits"),
                     ("what can't you do", "limits"), ("can you understand Kannada", "kannada"), ("do you use gmail", "gmail")]:
        a = parse(q)
        assert a is not None and a.kind == "capabilities" and a.params["which"] == which, q
    assert parse("what time is it") is None or parse("what time is it").kind != "capabilities"
    c = MacController(capabilities=reg(tmp_path))
    assert c.execute(parse("can you understand Kannada")).startswith("Not right now.")
    assert c.execute(parse("do you use gmail")).startswith("No, that isn't built yet.")
    first = c.execute(parse("what can you do")).split("\n")[0]
    assert "reliably" in first and "\n" not in first
    assert MacController().execute(parse("what can you do")) == "I can't check my own abilities right now."


def test_improve_yourself_is_refused_before_asking_when_it_is_switched_off(tmp_path):
    from backend.automation.self_improver import SelfImprover
    off = SelfImprover(repo=tmp_path, state_dir=tmp_path / "s", enabled=lambda: (False, "No policy file."))
    c = MacController(improver=off)
    assert "switched off" in c.protected_reason(parse("improve yourself and make the greeting shorter"))
    on = SelfImprover(repo=tmp_path, state_dir=tmp_path / "s", enabled=lambda: (True, ""))
    assert MacController(improver=on).protected_reason(parse("improve yourself and make the greeting shorter")) is None


def test_recall_speaks_long_term_facts_without_their_tags():
    class Mem:
        def search(self, q, n): return []
        def all(self, n): return []
        def recall_facts(self, q): return ["User prefers short spoken answers | When: 2026-12-19 | Involving: user"]
    out = MacController(memory=Mem()).execute(parse("what do you remember about my preferences"))
    assert out == "From our conversations: User prefers short spoken answers." and "When" not in out
