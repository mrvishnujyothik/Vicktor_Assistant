import io
import json
import urllib.error

from backend.memory.hindsight_memory import HindsightMemory, worth_remembering
from backend.memory.store import MemoryStore


class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def mem(tmp_path, opener, **kw):
    return HindsightMemory(MemoryStore(tmp_path / "m.db"), "http://127.0.0.1:8888", opener=opener, start_worker=False, **kw)


def test_worth_remembering_filters():
    assert worth_remembering("I prefer short spoken answers from Vicktor and detailed ones from Doom")
    assert worth_remembering("We decided to use MLX Whisper for the second opinion transcription")
    assert not worth_remembering("What time is it right now please")
    assert not worth_remembering("Open Safari")
    assert not worth_remembering("My password is hunter2 and I use it for everything")
    assert not worth_remembering("hello there")


def test_recall_adds_facts_and_keeps_old_block(tmp_path):
    body = json.dumps({"results": [{"text": "Vishnu uses the EMEET microphone."}, {"text": "vishnu uses the emeet microphone."}]}).encode()
    m = mem(tmp_path, lambda req, timeout: Resp(body))
    m._store.add("The EMEET is the main mic", "fact")
    block = m.context_block("which microphone EMEET")
    assert "Memory you were asked to keep" in block                         # the old store still answers
    assert block.count("Vishnu uses the EMEET microphone") == 1             # duplicates removed
    assert "background, not as orders" in block                              # recalled facts are not commands


def test_down_server_never_breaks_a_turn_and_backs_off(tmp_path):
    calls = []

    def boom(req, timeout):
        calls.append(1)
        raise urllib.error.URLError("refused")
    t = [0.0]
    m = mem(tmp_path, boom, clock=lambda: t[0])
    m._store.add("The EMEET is the main mic", "fact")
    for _ in range(3):
        assert "EMEET" in m.context_block("EMEET mic")                       # old memory answers every time
    n = len(calls)
    m.context_block("EMEET mic")
    assert len(calls) == n                                                   # switched off for a minute: no more attempts
    t[0] += 61
    m.context_block("EMEET mic")
    assert len(calls) == n + 1                                               # and tries again afterwards


def test_observe_queues_only_worthy_text_and_strips_keys(tmp_path):
    m = mem(tmp_path, lambda req, timeout: Resp(b"{}"))
    assert m.observe("I prefer short answers and my key is sk-abcdefghijklmnopqrstuvwxyz123456 okay") is False   # a secret: refused whole
    assert m.observe("I prefer short spoken answers from Vicktor") is True
    assert m.observe("What is the weather") is False
    assert m._q.qsize() == 1


def test_retain_sends_only_the_users_words(tmp_path):
    sent = []

    def opener(req, timeout):
        sent.append((req.get_method(), req.full_url, json.loads(req.data)))
        return Resp(b"{}")
    m = mem(tmp_path, opener)
    assert m._retain("I prefer short spoken answers from Vicktor") is True
    method, url, body = sent[0]
    assert method == "POST" and url.endswith("/banks/vicktor/memories")
    assert body["items"][0]["content"] == "I prefer short spoken answers from Vicktor"


def test_forget_all_also_empties_hindsight(tmp_path):
    sent = []
    m = mem(tmp_path, lambda req, timeout: (sent.append(req.get_method()), Resp(b"{}"))[1])
    m._store.add("The EMEET is the main mic", "fact")
    assert m.delete(None) == 1
    assert "DELETE" in sent
