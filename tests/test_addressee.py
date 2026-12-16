"""To him or about him: only a clear third-person mention is ignored; anything unclear stays a call."""
from backend.voice.addressee import classify
from tests.test_responsiveness import build, H, settle


def test_mentions_are_not_calls():
    for t in ("Vicktor is helping me with my project", "I told Vicktor to open it", "Doom said that already",
              "we were talking to Doom yesterday", "a project with Vicktor", "Victor always gets it wrong"):
        assert classify(t) == "MENTION", t


def test_real_calls_stay_calls():
    for t in ("Vicktor, open my project", "Hello Vicktor", "Hey Doom, is it raining", "Vicktor can you open my project",
              "Doom, run the tests", "Vicktor", "what time is it Vicktor", "Hello, Vicktor. How is Doom today"):
        assert classify(t) == "DIRECTED", t


def test_a_mention_does_not_start_a_conversation_or_get_answered():
    class Spy:
        sent = []
        def stream(self, *a): Spy.sent.append(a); yield "x"
        def cancel(self): pass
    a, spk = build(Spy(), strict_activation=True)
    a.handle(H("Vicktor is helping me with my project")); settle(a, spk)
    assert spk.said == [] and a.active_until == 0.0 and not Spy.sent
    a.handle(H("Hello Vicktor")); settle(a, spk)
    assert a.active_until > 0                                     # a real call still wakes him
