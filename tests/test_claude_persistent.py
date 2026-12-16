import json
import queue
import time

from backend.intelligence.claude_cli import ClaudeCodeClient
from backend.intelligence.response_generator import Responder


def ev(t):
    return json.dumps({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": t}}}) + "\n"


class FakeProc:
    """Speaks the stream-json protocol of a long-lived `claude -p`: one result per message written to it."""
    instances = []
    hold = False                       # when True, never answers (simulates a slow reply)

    def __init__(self, cmd, **kw):
        self.cmd, self.inbox, self._q, self.killed = cmd, [], queue.Queue(), False
        self.stdin = self.stdout = self
        FakeProc.instances.append(self)

    def write(self, x):
        self.inbox.append(json.loads(x)["message"]["content"])
        if FakeProc.hold:
            return
        n = len(self.inbox)
        for part in (f"Answer {n}. ", "Second sentence here."):
            self._q.put(ev(part))
        self._q.put(json.dumps({"type": "result", "result": f"Answer {n}. Second sentence here."}) + "\n")

    def flush(self): pass
    def __iter__(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            yield item
    def poll(self): return 1 if self.killed else None
    def kill(self):
        self.killed = True
        self._q.put(None)


def client(**kw):
    FakeProc.instances, FakeProc.hold = [], False
    return ClaudeCodeClient(popen=FakeProc, persistent=True, **kw)


def run(c, text, n, history=()):
    msgs = list(history) + [{"role": "user", "content": text, "n": n}]
    return "".join(c.stream("claude-haiku-5-5", "SYS", msgs))


def test_one_warm_process_serves_many_turns_and_only_new_text_is_sent():
    c = client()
    c._warm_one("claude-haiku-5-5", "SYS")                                  # primed in the background at start-up
    assert len(FakeProc.instances) == 1 and "OK" in FakeProc.instances[0].inbox[0]
    h = []
    assert run(c, "first question", 0, h).startswith("Answer 2.")           # (2nd message to that process: warm-up was 1st)
    p = FakeProc.instances[0]
    assert "first question" in p.inbox[1] and len(FakeProc.instances) == 1
    h += [{"role": "user", "content": "first question", "n": 0}, {"role": "assistant", "content": "Answer", "n": 1}]
    run(c, "second question", 2, h)
    assert p.inbox[2] == "second question"                                   # no history repeated: the process remembers
    assert len(FakeProc.instances) == 1 and c.sessions[("haiku", "SYS")].known_n == 3


def test_other_voice_gets_a_digest_of_what_it_missed():
    c = client()
    h = [{"role": "user", "content": "q1", "n": 0}, {"role": "assistant", "content": "a1", "n": 1}]
    run(c, "q2", 2, h)                                                       # voice A answers q2 (n=2, its reply n=3)
    h += [{"role": "user", "content": "q2", "n": 2}, {"role": "assistant", "content": "a2", "n": 3}]
    list(c.stream("claude-opus-5-5", "SYS-DOOM", h + [{"role": "user", "content": "q3", "n": 4}]))   # voice B, first use
    assert "q1" in FakeProc.instances[1].inbox[0] and "q3" in FakeProc.instances[1].inbox[0]
    h += [{"role": "user", "content": "q3", "n": 4}, {"role": "assistant", "content": "a3", "n": 5}]
    list(c.stream("claude-haiku-5-5", "SYS", h + [{"role": "user", "content": "q4", "n": 6}]))        # back to A: it missed q3/a3
    last = FakeProc.instances[0].inbox[-1]
    assert "q3" in last and "a3" in last and last.rstrip().endswith("q4") and "q1" not in last


def test_cancel_mid_answer_ends_quietly_and_next_turn_gets_a_fresh_process():
    c = client()
    g = c.stream("claude-haiku-5-5", "SYS", [{"role": "user", "content": "q", "n": 0}])
    assert next(g).startswith("Answer")
    c.cancel()                                                               # you talked over it
    rest = list(g)                                                           # generator ends without raising
    assert FakeProc.instances[0].killed and not any("couldn't" in x for x in rest)
    time.sleep(0.2)                                                          # a replacement is warmed in the background
    assert run(c, "next", 2).startswith("Answer")
    assert len(FakeProc.instances) >= 2


def test_closing_the_generator_abandons_the_process():
    c = client()
    g = c.stream("claude-haiku-5-5", "SYS", [{"role": "user", "content": "q", "n": 0}])
    next(g); g.close()
    assert FakeProc.instances[0].killed


def test_responder_streams_through_warm_sessions_and_keeps_numbering():
    FakeProc.instances, FakeProc.hold = [], False
    r = Responder(client=ClaudeCodeClient(popen=FakeProc, persistent=True), persona="vicktor", address_as="Master Vishnu")
    r.warm()
    time.sleep(0.3)
    assert len(FakeProc.instances) == 2                                      # one per voice
    out = list(r.reply_stream("explain dns"))
    assert out and r.history[-1]["n"] == r.history[-2]["n"] + 1
    list(r.reply_stream("what time is it"))                                   # local answer: still numbered
    list(r.reply_stream("and the date?"))
    assert [m["n"] for m in r.history] == list(range(len(r.history)))


def test_dead_process_falls_back_to_one_shot():
    class Dead(FakeProc):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._q.put(None)                                                # exits immediately
    ones = []
    class OneShot:
        def __init__(self, cmd, **kw):
            ones.append(cmd)
            self.stdin = type("S", (), {"write": lambda s, x: None, "close": lambda s: None})()
            self.stdout = iter([ev("Fallback answer."), json.dumps({"type": "result", "result": "x"}) + "\n"])
        def wait(self, timeout=None): return 0
        def poll(self): return None
        def kill(self): pass
    c = ClaudeCodeClient(popen=lambda cmd, **kw: (Dead(cmd, **kw) if "--input-format" in cmd else OneShot(cmd, **kw)), persistent=True)
    assert "".join(c.stream("claude-haiku-5-5", "SYS", [{"role": "user", "content": "q", "n": 0}])) == "Fallback answer."
