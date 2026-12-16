"""When Claude's allowance runs out: lighter Claude model, then a local backup, always announced, never passed off as Claude."""
import io
import json
import time

import pytest

from backend.intelligence.backup_brain import ClaudeError, error_from, is_limit, retry_after_from
from backend.intelligence.claude_cli import ClaudeCodeClient
from backend.intelligence.response_generator import Responder
from tests.test_conversation import ask, talk


class Claude:
    """Claude stand-in: raises a usage-limit error for the models in `limited`, answers otherwise. Records every call."""
    def __init__(self, limited=(), error=None):
        self.limited, self.calls, self.error = set(limited), [], error
    def stream(self, model, system, messages):
        self.calls.append(model)
        if self.error:
            raise self.error
        if model in self.limited:
            raise error_from("Claude AI usage limit reached|%d" % (time.time() + 3600))
        yield "Claude answers this properly. "
    def cancel(self): pass


class Local:
    def __init__(self, up=True): self.up, self.calls = up, 0
    def available(self): return self.up
    def stream(self, model, system, messages):
        self.calls += 1
        yield "Local brain here. "
        yield "Short answer."
    def cancel(self): pass


def make(claude, local=None, persona="vicktor"):
    r = Responder("claude-haiku-5-5", client=claude, persona=persona, address_as="Master Vishnu",
                  persona_models={"doom": "claude-opus-5-5"})
    events = []
    r.on_backup = lambda active, detail: events.append((active, detail))
    if local is not None:
        r.backup, r.backup_name = local, "qwen3.5:2b"
    return r, events


def say(r, text="Explain how DNS works in detail."):
    return " ".join(r.reply_stream(text))


# ---------------------------------------------------------------- recognising a limit
def test_limit_messages_are_recognised_and_reset_times_parsed():
    now = 1_800_000_000.0
    assert retry_after_from("Claude AI usage limit reached|%d" % (now + 7200), now) == 7200
    assert retry_after_from("You've hit your limit, resets in 2 hours", now) == 7200
    assert retry_after_from("rate limited, try again in 5 minutes", now) == 300
    assert retry_after_from("nothing useful here", now) is None
    for text in ("Claude AI usage limit reached", "429 Too Many Requests", "You've hit your limit", "overloaded_error", "credit balance is too low"):
        assert is_limit(RuntimeError(text)), text
    for text in ("claude process ended", "connection reset", "timed out"):
        assert not is_limit(RuntimeError(text)), text
    assert error_from("usage limit reached").limit and not error_from("boom").limit


def test_a_claude_error_result_is_raised_never_spoken_as_an_answer():
    lines = [json.dumps({"type": "result", "is_error": True, "result": "You've hit your limit · resets in 3 hours"}) + "\n"]

    class P:
        stdin = io.StringIO(); stdout = iter(lines)
        def wait(self, timeout=None): return 1
        def poll(self): return 1
        def kill(self): pass
    c = ClaudeCodeClient(persistent=False)
    c._popen = lambda *a, **k: P()
    with pytest.raises(ClaudeError) as ei:
        list(c._stream_oneshot("claude-haiku-5-5", "sys", [{"role": "user", "content": "hi"}]))
    assert ei.value.limit and 10000 < ei.value.retry_after < 11000


# ---------------------------------------------------------------- the fallback chain
def test_limit_switches_to_the_local_backup_announces_it_once_and_stops_hammering_claude():
    claude, local = Claude(limited={"claude-haiku-5-5"}), Local()
    r, events = make(claude, local)
    first = say(r)
    assert first.startswith("Claude's allowance is used up, Master Vishnu") and "Local brain here." in first
    assert events == [(True, "qwen3.5:2b")] and len(claude.calls) == 1
    second = say(r, "And what about caching?")
    assert "allowance is used up" not in second and "Local brain here." in second          # announced once per episode
    assert len(claude.calls) == 1 and local.calls == 2                                      # Claude was left alone while limited
    assert r.history[-1]["content"].startswith("Local brain here.") and len(r.history) == 4   # the conversation is kept


def test_claude_is_tried_again_after_the_reset_time_and_the_switch_back_is_reported():
    claude, local = Claude(limited={"claude-haiku-5-5"}), Local()
    r, events = make(claude, local)
    say(r)
    claude.limited.clear()                                  # allowance renewed
    r.limited_until = time.time() - 1
    assert say(r, "Next question please.") == "Claude answers this properly."
    assert events[-1] == (False, "Claude is available again") and len(claude.calls) == 2


def test_doom_falls_back_to_claudes_lighter_model_before_any_local_brain():
    claude, local = Claude(limited={"claude-opus-5-5"}), Local()
    r, events = make(claude, local, persona="doom")
    assert say(r) == "Claude answers this properly."
    assert claude.calls == ["claude-opus-5-5", "claude-haiku-5-5"] and local.calls == 0
    assert (True, "lighter Claude model") in events
    assert r.limited_until == 0.0                           # only the big model was limited


def test_without_a_working_backup_it_says_so_honestly_and_invents_nothing():
    claude = Claude(limited={"claude-haiku-5-5"})
    for local in (None, Local(up=False)):
        r, _ = make(claude, local)
        out = say(r)
        assert "usage limit has been reached" in out and "Mac commands still work" in out and "minutes" in out
        assert "Local brain" not in out and "Claude answers" not in out


def test_ordinary_outages_are_not_mistaken_for_a_limit():
    claude, local = Claude(error=RuntimeError("claude process ended")), Local()
    r, events = make(claude, local)
    out = say(r)
    assert "can't reach Claude" in out and local.calls == 0 and not events and len(claude.calls) == 2   # retried once, then honest


def test_your_own_daily_cap_uses_the_backup_not_claude():
    claude, local = Claude(), Local()
    r, events = make(claude, local)
    r.skip_claude_next = True
    out = say(r)
    assert "daily Claude limit you set has been reached" in out and "Local brain here." in out and claude.calls == []
    r2, _ = make(claude, None)
    r2.skip_claude_next = True
    assert "daily Claude limit you set" in say(r2) and claude.calls == []


# ---------------------------------------------------------------- through the assistant
def test_assistant_shows_the_switch_on_screen_and_keeps_local_commands_working():
    a, spk, spy = talk(bus=True)
    claude, local = Claude(limited={"claude-haiku-5-5"}), Local()
    a.responder.client = claude
    a.responder.backup, a.responder.backup_name = local, "qwen3.5:2b"
    a.responder.model = "claude-haiku-5-5"
    ask(a, spk, "Explain how a firewall works in detail.")
    notes = [e["text"] for e in a.bus.history if e["type"] == "note"]
    assert any("Claude is limited right now: answering with qwen3.5:2b (not Claude)" in n for n in notes)
    assert any("Local brain here." in t for _, t in spk.said)
    ask(a, spk, "what time is it")
    assert any("It's" in t for _, t in spk.said)
    assert a.metrics is not None and a.metrics.summary()["errors"]
