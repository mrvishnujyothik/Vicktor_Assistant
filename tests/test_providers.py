"""Provider fallback, cloud gating, usage counting and caps."""
import json
import stat

import numpy as np
import pytest

from backend.voice import providers as pv
from backend.voice.providers import FallbackSTT, Provider, UsageTracker, build_stt, privacy_summary
from tests.test_conversation import Spy, ask, talk


class OK:
    def __init__(self, text="hello"): self.text, self.multilingual = text, False
    def transcribe(self, audio): return self.text


class Boom:
    def transcribe(self, audio): raise OSError("model file corrupt")


def test_second_provider_transcribes_when_the_first_fails_and_the_event_is_reported():
    events, u = [], UsageTracker(None)
    stt = FallbackSTT([Boom(), OK("from backup")], ["primary", "secondary"], lambda k, w: events.append((k, w)), u)
    assert stt.transcribe(np.zeros(10, np.float32)) == "from backup"
    assert ("stt_error", "primary: OSError") in events and any(k == "stt_fallback" for k, _ in events)
    assert u.count("secondary") == 1 and u.count("primary") == 0
    assert stt.failures == [1, 0]


def test_all_providers_failing_is_an_error_not_a_made_up_transcript():
    stt = FallbackSTT([Boom(), Boom()], ["a", "b"])
    with pytest.raises(RuntimeError, match="all speech recognisers failed"):
        stt.transcribe(np.zeros(10, np.float32))


def test_attributes_pass_through_to_the_primary_so_it_still_looks_like_one_recogniser():
    p = OK(); stt = FallbackSTT([p, OK()], ["a", "b"])
    assert stt.multilingual is False


def test_cloud_provider_is_never_built_without_allow_cloud_and_is_skipped_at_its_cap(monkeypatch):
    built = []
    cloudy = Provider("cloudy", "proprietary", True, lambda cfg, model: built.append("x") or OK("cloud text"), "")
    local = Provider("local", "MIT", False, lambda cfg, model: OK("local text"), "")
    monkeypatch.setitem(pv.STT_PROVIDERS, "cloudy", cloudy)
    monkeypatch.setitem(pv.STT_PROVIDERS, "local", local)
    s = build_stt({"providers": {"stt": ["cloudy", "local"]}}, "m")
    assert built == [] and s.transcribe(None) == "local text"                      # the cloud one was not even constructed
    u = UsageTracker(None, limits={"cloudy": 2})
    s = build_stt({"providers": {"stt": ["cloudy", "local"], "allow_cloud": True}}, "m", u)
    assert [s.transcribe(None) for _ in range(4)] == ["cloud text", "cloud text", "local text", "local text"]   # capped after 2
    assert u.count("cloudy") == 2 and privacy_summary({"providers": {"stt": ["cloudy"], "allow_cloud": True}}, "Claude", u)["audio_leaves_mac"] is True
    with pytest.raises(ValueError, match="unknown STT provider"):
        build_stt({"providers": {"stt": ["nope"]}}, "m")
    with pytest.raises(ValueError, match="no usable"):
        build_stt({"providers": {"stt": ["cloudy"]}}, "m")


def test_default_config_is_local_only():
    s = privacy_summary({"providers": {"stt": ["faster-whisper"]}}, "Claude (Claude Code login)", UsageTracker(None))
    assert s["audio_leaves_mac"] is False and s["text_to"].startswith("Claude") and s["allow_cloud"] is False
    assert not pv.STT_PROVIDERS["faster-whisper"].cloud and pv.STT_PROVIDERS["faster-whisper"].licence.startswith("MIT")


def test_usage_is_counted_per_day_saved_privately_and_survives_a_restart(tmp_path):
    day = ["2026-12-16"]
    f = tmp_path / "usage.json"
    u = UsageTracker(f, limits={"claude": 3}, today=lambda: day[0])
    for _ in range(3):
        u.record("claude", cloud=True)
    assert not u.allowed("claude") and stat.S_IMODE(f.stat().st_mode) == 0o600
    again = UsageTracker(f, limits={"claude": 3}, today=lambda: day[0])
    assert again.count("claude") == 3 and not again.allowed("claude")
    day[0] = "2026-12-17"
    assert again.allowed("claude") and again.count("claude") == 0                # a new day starts fresh
    f.write_text("not json")
    assert UsageTracker(f).count("claude") == 0                                  # a damaged file never breaks startup


def test_claude_requests_are_counted_and_the_daily_cap_is_honoured_out_loud():
    a, spk, spy = talk()
    a.usage = UsageTracker(None, limits={"claude": 2})
    ask(a, spk, "Explain the first idea to me in detail.")
    ask(a, spk, "Explain the second idea to me in detail.")
    assert len(spy.sent) == 2 and a.usage.count("claude") == 2
    ask(a, spk, "Explain the third idea to me in detail.")
    assert len(spy.sent) == 2                                                    # not sent: the cap you set
    assert any("daily Claude limit" in t for _, t in spk.said)
    ask(a, spk, "what time is it")                                               # local answers still work
    assert any("It's" in t for _, t in spk.said)
