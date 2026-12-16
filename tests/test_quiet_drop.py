"""Weak voice match + doubtful words = stay quiet; never nag with 'did you mean'; 'close the bot' means go quiet."""
from backend.voice.listener import Heard
from tests.test_conversation import ask, talk


def line(text, score, quality="ok", conf=0.9, status="verified", speaker="owner"):
    return Heard(text, False, "", 1.0, 0.1, 0.1, speaker, score, status, stt_conf=conf, quality=quality)


def test_weak_match_with_doubtful_words_is_answered_by_nobody():
    a, spk, spy = talk(bus=True)
    a.gated = True
    a.handle(line("PFOB is due complete by a set day", 0.25, quality="low", conf=0.3, speaker=None, status="unknown")); a.responder.client and None
    assert spy.sent == [] and spk.said == []
    notes = [e["text"] for e in a.bus.history if e["type"] == "note"]
    assert any("stayed quiet" in n for n in notes)


def test_weak_match_with_clear_words_is_still_answered():
    a, spk, spy = talk()
    a.gated = True
    a.handle(line("explain how a firewall works", 0.28, speaker=None, status="unknown"))
    import time; time.sleep(0.5)
    assert spy.sent                                       # clear speech mid-conversation is never junk


def test_a_good_match_is_answered_even_when_the_words_were_doubtful():
    a, spk, spy = talk()
    a.gated = True
    ask(a, spk, "Hello there")                            # warm the conversation
    a.handle(line("tell me about that thing", 0.62, quality="low", conf=0.3))
    import time; time.sleep(0.4)
    assert any("tell me about" in m for m in spy.sent)    # it is your voice: he asks "did you mean", he does not ignore you


def test_he_stops_asking_did_you_mean_after_two_in_a_row():
    a, spk, spy = talk(bus=True)
    for i in range(4):
        a.handle(line(f"mumble number {i}", 0.7, quality="low", conf=0.2))
        import time; time.sleep(0.25)
    assert len(spy.sent) == 2                             # asked twice, then quiet
    notes = [e["text"] for e in a.bus.history if e["type"] == "note"]
    assert any("not asking again" in n for n in notes)
    ask(a, spk, "what is a firewall")                     # a clear question resets it
    a.handle(line("another mumble", 0.7, quality="low", conf=0.2)); import time; time.sleep(0.25)
    assert len(spy.sent) == 4


def test_close_the_bot_and_go_away_mean_go_quiet_not_quit_an_app():
    for phrase in ("close the bot", "quit bot", "go away", "hide yourself", "close vicktor"):
        a, spk, spy = talk()
        ask(a, spk, phrase)
        assert a.active_until == 0.0, phrase                # standing by, and no app was asked about
        assert not any("application" in t for _, t in spk.said), phrase
    a, spk, spy = talk()
    ask(a, spk, "close safari")
    assert a.active_until > 0                              # real apps are untouched
