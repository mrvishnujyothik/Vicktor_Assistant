"""Strict activation: silent until 'Hello Vicktor' / 'Hello Doom'; a bare 'stop' silences everything again."""
import time

from backend.automation.intents import parse
from tests.test_responsiveness import H, SlowClaude, build, settle


def strict(client=None, **cfg):
    return build(client, strict_activation=True, **cfg)


def test_silent_until_called_with_hello():
    a, spk = strict(SlowClaude())
    assert a.active_until == 0.0                                     # silent from launch
    for phrase in ("what time is it", "good morning everyone", "open Safari", "stop"):
        a.handle(H(phrase))
    settle(a, spk)
    assert spk.said == []                                            # nothing said to him by name: he stays silent
    a.handle(H("Hello Vicktor"))
    assert spk.said[-1][1]                                           # greets
    assert a.active_until > 0


def test_his_name_in_your_voice_also_calls_him_without_hello():
    for phrase, who in (("Vicktor what time is it", "vicktor"), ("Doom, explain DNS.", "doom"), ("Vicktor", "vicktor")):
        a, spk = strict(SlowClaude())
        a.handle(H(phrase))
        settle(a, spk)
        assert a.active_until > 0 and spk.said and a.persona_key == who, phrase


def test_a_clearly_different_voice_saying_his_name_does_not_call_him():
    a, spk = strict(SlowClaude())
    a.gated = True
    a.handle(H("Vicktor what time is it", None, "unknown"))
    settle(a, spk)
    assert a.active_until == 0.0 and spk.said == []


def test_hello_doom_wakes_doom_and_conversation_continues_without_wake_word():
    a, spk = strict(SlowClaude())
    a.handle(H("Hello Doom."))
    assert a.persona_key == "doom" and spk.said[-1][0] == "doom"
    n = len(spk.said)
    a.handle(H("what time is it"))                                   # no wake word needed once called
    assert len(spk.said) == n + 1 and "It is " in spk.said[-1][1] and "Doom permits" not in spk.said[-1][1]


def test_hello_with_a_command_runs_it():
    a, spk = strict()
    a.handle(H("Hey Vicktor what time is it?"))
    assert len(spk.said) == 1 and "3" not in "" and "It's" in spk.said[0][1]


def test_stop_is_silent_cancels_everything_and_needs_hello_to_resume():
    a, spk = strict(SlowClaude(delay=0.4))
    a.handle(H("Hello Vicktor"))
    a.handle(H("explain how the internet works."))                    # slow answer in flight
    time.sleep(0.05)
    assert a._inflight
    n = len(spk.said)
    a.handle(H("Stop."))
    assert a.active_until == 0.0 and not a._inflight and spk.stops >= 1
    settle(a, spk)
    time.sleep(0.6)
    assert len(spk.said) == n                                        # the cancelled answer is never spoken; no "standing by" either
    a.handle(H("what time is it"))
    assert len(spk.said) == n                                        # still silent: nobody called him
    a.handle(H("Hello Vicktor"))
    assert len(spk.said) == n + 1                                    # speaks again only after being called


def test_stop_variants_but_not_stop_the_music():
    for phrase in ("stop", "Stop it.", "Doom, stop!", "okay stop", "stop talking", "be quiet", "shut up", "enough"):
        a, spk = strict()
        a.handle(H("Hello Vicktor")); a.handle(H(phrase))
        assert a.active_until == 0.0, phrase
    a, spk = strict()
    a.handle(H("Hello Vicktor"))
    a.handle(H("stop the music"))                                    # a media command, not a stop
    assert a.active_until > 0
    assert parse("stop the music").kind == "media"


def test_held_fragment_and_pending_confirmation_die_on_stop():
    a, spk = strict(SlowClaude())
    a.handle(H("Hello Vicktor"))
    a.handle(H("I have been thinking about my learning plan and"))   # held, waiting for the rest
    assert a._held
    a.handle(H("stop"))
    time.sleep(0.5)
    assert a._held == "" and a._timer is None and not a.responder.history


def test_background_task_results_do_not_break_the_silence():
    a, spk = strict()
    a._notify("The tests passed.")                                    # coding agent finishes while in standby
    assert spk.said == []
    a.handle(H("Hello Vicktor")); n = len(spk.said)
    a._notify("The tests passed.")
    assert len(spk.said) == n + 1


def test_typing_in_the_dashboard_counts_as_calling():
    a, spk = strict()
    a.ui_text("what time is it")
    assert len(spk.said) == 1 and a.active_until > 0


def test_strict_mode_can_be_turned_off():
    a, spk = build(strict_activation=False)
    a.handle(H("Vicktor what time is it?"))
    assert len(spk.said) == 1
