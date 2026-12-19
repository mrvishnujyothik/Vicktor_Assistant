"""Replays every interaction that once went wrong (tests/regression/cases.jsonl) so the same mistake cannot return.
The improvement engine may not edit the cases (the folder is on its NEVER list); it may only propose candidates in data/regression."""
import json
from pathlib import Path

import pytest

from backend.automation.intents import parse
from backend.automation.self_improver import SelfImprover
from tests.test_automation import H, build, ctl

CASES = [json.loads(ln) for ln in (Path(__file__).parent / "regression" / "cases.jsonl").read_text().splitlines() if ln.strip()]


def test_the_case_file_is_well_formed_and_ids_are_unique():
    assert len(CASES) >= 10
    assert len({c["id"] for c in CASES}) == len(CASES)
    for c in CASES:
        assert c["kind"] in ("intent", "precheck", "turn", "improve_off", "profile") and c["source"] and c["expect"] is not None


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_regression_case(case, tmp_path):
    kind, exp = case["kind"], case["expect"]
    if kind == "intent":
        got = parse(case["text"])
        assert (got.kind if got else None) == exp["kind"], f"{case['id']} ({case['source']})"
    elif kind == "precheck":
        msg = ctl(tmp_path).protected_reason(parse(case["text"]))
        assert msg and exp["contains"] in msg, f"{case['id']} ({case['source']}): {msg!r}"
    elif kind == "profile":
        from backend.memory.profile import OwnerProfile
        pf = OwnerProfile(tmp_path / "m.db")
        for line in case["say"]:
            pf.learn(line, "owner-voice")
        got = pf.get(exp["slot"])
        assert got and got["value"] == exp["value"], f"{case['id']} ({case['source']}): {got}"
        if "active" in exp:
            assert pf.count() == exp["active"]
    elif kind == "improve_off":
        off = SelfImprover(repo=tmp_path, state_dir=tmp_path / "s", enabled=lambda: (False, "No policy file."))
        from backend.automation.mac_controller import MacController
        msg = MacController(improver=off).protected_reason(parse(case["text"]))
        assert msg and exp["contains"] in msg
    else:
        t = [0.0]
        a, spk, mac = build(tmp_path, t)
        a.handle(H(case["say"]))
        said = " ".join(spk.said).lower()
        if "actions" in exp:
            assert mac.done == exp["actions"], f"{case['id']} ({case['source']}): {mac.done}"
        if "persona" in exp:
            assert a.persona_key == exp["persona"], f"{case['id']}: {a.persona_key}"
        for bad in exp.get("spoken_not_contains", []):
            assert bad not in said, f"{case['id']}: said {said!r}"
        for good in exp.get("spoken_contains", []):
            assert good.lower() in said
