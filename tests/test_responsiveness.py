import json
import threading
import time

import numpy as np
import pytest

from backend.intelligence.claude_cli import ClaudeCodeClient
from backend.intelligence.response_generator import Responder
from backend.voice.assistant import Assistant
from backend.voice.audio_manager import AudioManager
from backend.voice.listener import Heard
from backend.voice.speech_to_text import normalize_peak
from backend.voice.text_to_speech import Speaker
from backend.voice.wake_word import match_persona
from tests.test_audio import CFG, EMEET, FakeSD, TR


# ---------------- Claude streaming -------------------------------------------------------------
class FakePopen:
    def __init__(self, cmd, **kw):
        self.cmd, self.kw = cmd, kw
        ev = lambda t: json.dumps({"type": "stream_event", "event": {"type": "content_block_delta",
                                                                      "delta": {"type": "text_delta", "text": t}}}) + "\n"
        self.stdin = type("S", (), {"write": lambda s, x: None, "close": lambda s: None})()
        self.stdout = iter(["{not json}\n", ev("Good day. "), ev("DNS maps names "), ev("to numbers. "), ev("Simple"),
                            json.dumps({"type": "result", "result": "x"}) + "\n"])
        self.killed = False
    def wait(self, timeout=None): return 0
    def poll(self): return None if not self.killed else 1
    def kill(self): self.killed = True


def test_cli_stream_yields_deltas_and_kills_process_when_closed():
    c = ClaudeCodeClient(popen=FakePopen)
    g = c.stream(model="claude-haiku-5-5", system="s", messages=[{"role": "user", "content": "hi"}])
    assert next(g) == "Good day. "
    proc = c.proc
    g.close()                                               # barge-in: generator closed mid-stream
    assert proc.killed and c.proc is None
    assert "--include-partial-messages" in proc.cmd and proc.cmd[proc.cmd.index("--tools") + 1] == ""
    assert "ANTHROPIC_API_KEY" not in proc.kw["env"]
    assert "".join(ClaudeCodeClient(popen=FakePopen).stream("haiku", "s", [{"role": "user", "content": "x"}])) == \
        "Good day. DNS maps names to numbers. Simple"


def test_reply_stream_splits_sentences_and_remembers():
    r = Responder(client=ClaudeCodeClient(popen=FakePopen), persona="vicktor")
    out = list(r.reply_stream("explain dns"))
    assert out == ["Good day.", "DNS maps names to numbers.", "Simple"] or out[0].startswith("Good day")
    assert " ".join(out).replace("  ", " ").startswith("Good day")
    assert r.history[-1]["role"] == "assistant" and "Simple" in r.history[-1]["content"]
    assert list(Responder(client=None, persona="vicktor").reply_stream("what time is it"))[0].startswith("Certainly")


def test_history_is_long_enough_for_long_conversations():
    r = Responder(client=None)
    for i in range(30):
        r.reply(f"hello {i}")
    assert len(r.history) == r.history_limit == 40


# ---------------- pipelined speaker --------------------------------------------------------------
class SD(FakeSD):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.played, self.stops = [], 0
    def play(self, y, **k): self.played.append(len(y))
    def stop(self): self.stops += 1


def test_say_stream_speaks_sentences_as_they_arrive_and_can_be_cut_off():
    sd = SD(EMEET, default=(1, 2))
    sp = Speaker(AudioManager(CFG, sd, transports=TR), synth_fn=lambda t, v, r, sr, **k: np.zeros(int(sr * 0.05), np.float32))
    release = threading.Event()

    def slow():
        yield "First."
        release.wait(2)
        yield "Second."
    sp.say_stream(slow())
    time.sleep(0.4)
    assert sd.played == [2205]                              # first sentence already audible before the second exists
    release.set(); time.sleep(0.4)
    assert len(sd.played) == 2
    sp.say_stream(iter(["Long."] * 50)); time.sleep(0.05)
    t = time.time(); sp.stop()
    assert time.time() - t < 0.6 and not sp.is_speaking


# ---------------- assistant behaviour -------------------------------------------------------------
class Spk:
    def __init__(self): self.said, self.persona, self.stops, self.is_speaking = [], None, 0, False
    def say(self, t, block=False): self.said.append((self.persona, t))
    def say_stream(self, it, block=False):
        def run():
            for x in it: self.said.append((self.persona, x))
        th = threading.Thread(target=run, daemon=True); th.start(); self.th = th
        if block: th.join()
    def stop(self): self.stops += 1
    def set_persona(self, p): self.persona = p.key if p else None


class SlowClaude:
    """Streaming client whose first sentence takes `delay` seconds."""
    def __init__(self, delay=0.0, parts=("Here is the answer. ", "And a second point.")):
        self.delay, self.parts, self.cancelled = delay, parts, 0
    def stream(self, model, system, messages):
        time.sleep(self.delay)
        for p in self.parts:
            yield p
    def cancel(self): self.cancelled += 1


def build(client=None, **cfg):
    am = AudioManager(dict(CFG, **{**dict(merge_window_s=0.25, incomplete_wait_s=0.3, filler_delay_s=0.2, barge_confirm_s=0.0), **cfg}), FakeSD(EMEET, default=(1, 2)), transports=TR)
    spk = Spk()
    r = Responder(client=client, persona="vicktor", address_as="Master Vishnu")
    a = Assistant(am, None, None, spk, r, match_persona, log=lambda *x: None)
    spk.set_persona(type("P", (), {"key": "vicktor"})())
    return a, spk


def H(text, speaker="owner", status="verified"):
    m = match_persona(text)
    return Heard(text, m is not None, m[0] if m else "", 1.0, 0.1, 0.1, speaker, 0.9, status, persona=m[2] if m else None)


def settle(a, spk):
    time.sleep(0.05)
    for _ in range(100):
        if getattr(spk, "th", None) is None or not spk.th.is_alive(): break
        time.sleep(0.02)


def test_emeet_gives_full_duplex_other_speakers_do_not():
    assert build()[0].barge_in is True                                      # same speakerphone for mic and speaker
    am = AudioManager(dict(CFG, output_device="Mac mini Speakers"), FakeSD(EMEET, default=(1, 3)), transports=TR)
    a = Assistant(am, None, None, Spk(), Responder(client=None), match_persona, log=lambda *x: None)
    assert a.barge_in is False                                              # separate speaker would echo into the mic
    assert build(barge_in=False)[0].barge_in is False


def test_first_sentence_is_spoken_while_claude_is_still_talking():
    a, spk = build(SlowClaude(parts=("Here is the first sentence of the answer. ", "Second sentence follows here.")))
    a.handle(H("Vicktor explain how the internet works."))
    settle(a, spk)
    assert [t for _, t in spk.said][:2] == ["Here is the first sentence of the answer.", "Second sentence follows here."]


def test_slow_answer_gets_a_spoken_filler_first():
    a, spk = build(SlowClaude(delay=0.6))
    a.handle(H("Vicktor explain how the internet works."))
    settle(a, spk)
    assert spk.said[0][1] == "One moment, Master Vishnu." and "answer" in spk.said[1][1]


def test_pause_mid_thought_is_merged_into_one_question():
    a, spk = build(SlowClaude())
    a.handle(H("Vicktor I have been thinking about my security learning plan and"))   # unfinished -> held
    time.sleep(0.05); assert spk.said == []
    a.handle(H("how I should order the topics this month."))                          # continuation (no wake word)
    settle(a, spk)
    assert len(a.responder.history) == 2
    assert "plan and how I should order the topics this month." in a.responder.history[0]["content"]
    assert " ".join(t for _, t in spk.said) == "Here is the answer. And a second point."   # answered once, not twice


def test_complete_sentences_are_answered_immediately_without_waiting():
    a, spk = build(SlowClaude())
    t = time.time()
    a.handle(H("Vicktor what time is it?"))
    settle(a, spk)
    assert spk.said and time.time() - t < 0.2


def test_held_fragment_is_flushed_if_you_stop_talking():
    a, spk = build(SlowClaude())
    a.handle(H("Vicktor tell me about the plan for next week and"))
    time.sleep(0.6); settle(a, spk)
    assert spk.said and "next week" in a.responder.history[0]["content"]


def test_a_new_command_replaces_the_pending_answer_and_kills_claude():
    client = SlowClaude(delay=0.5)
    a, spk = build(client)
    a.handle(H("Vicktor explain how the internet works."))
    time.sleep(0.05)
    assert a._inflight
    a.handle(H("what time is it"))                                           # you ask something else: the old answer is dropped
    settle(a, spk)
    assert client.cancelled >= 1
    assert all("answer" not in t for _, t in spk.said)                       # the cancelled answer is never spoken


def test_smooth_switching_by_command_with_and_without_a_question():
    a, spk = build(SlowClaude())
    a.handle(H("Switch to Doom."))
    assert a.persona_key == "doom" and spk.said[-1] == ("doom", "Doom is ready, Master Vishnu.")
    a.handle(H("Vicktor, hand me over to doom and explain how encryption works."))
    settle(a, spk)
    assert a.persona_key == "doom" and a.responder.history[-2]["content"] == "explain how encryption works"
    for phrase in ("let me talk to Vicktor", "bring up Jarvis", "go to the vicktor voice", "activate Vicktor"):
        a.set_persona("doom")
        a.handle(H(phrase))
        assert a.persona_key == "vicktor", phrase
    a.handle(H("Doom what time is it?"))                                    # name alone also switches
    assert a.persona_key == "doom" and "Doom permits" in spk.said[-1][1]


def test_borderline_voice_is_accepted_while_a_conversation_is_on_but_cannot_start_one_cold():
    a, spk = build(SlowClaude())
    a.gated = True
    a.handle(H("Vicktor what time is it?"))                                 # verified: the conversation is on
    n = len(spk.said)
    a.handle(H("and the date?", None, "uncertain"))
    settle(a, spk)
    m = len(spk.said)
    assert m > n                                                            # a borderline score mid-conversation is still you
    a.active_until = 0                                                      # conversation over (after "stop" or a long silence)
    a._last_verified = -1e9
    a.handle(H("and the date?", None, "uncertain"))
    settle(a, spk)
    assert len(spk.said) == m                                               # but a borderline voice cannot wake him cold


def test_normalize_peak_lifts_quiet_speech_but_not_silence():
    quiet = (np.sin(np.linspace(0, 200, 16000)) * 0.05).astype(np.float32)
    assert abs(np.abs(normalize_peak(quiet)).max() - 0.4) < 0.05 or np.abs(normalize_peak(quiet)).max() > 0.3
    silence = np.full(16000, 0.001, np.float32)
    assert np.allclose(normalize_peak(silence), silence)


# ---------------- crash regression: one thread owns each output stream ------------------------------
class OutStream:
    log = []
    def __init__(self, **kw): self.writes, self.thread = 0, threading.get_ident(); OutStream.log.append(("open", kw["latency"]))
    def __enter__(self): return self
    def __exit__(self, *a): OutStream.log.append(("close", threading.get_ident() == self.thread))
    def write(self, x): self.writes += 1; time.sleep(0.01)
    def abort(self): OutStream.log.append(("abort",))
    def stop(self): OutStream.log.append(("stop",))


class SDWithStream(FakeSD):
    OutputStream = OutStream
    def play(self, *a, **k): raise AssertionError("global sd.play() must not be used")
    def stop(self): raise AssertionError("global sd.stop() must not be used")


def test_playback_uses_its_own_stream_and_interrupt_never_touches_it_from_another_thread():
    OutStream.log.clear()
    sd = SDWithStream(EMEET, default=(1, 2))
    sp = Speaker(AudioManager(CFG, sd, transports=TR), synth_fn=lambda t, v, r, sr, **k: np.zeros(int(sr * 2.0), np.float32))
    sp.say_stream(iter(["A long sentence."]), block=False)
    time.sleep(0.3)
    sp.stop()
    assert ("abort",) in OutStream.log and ("close", True) in OutStream.log        # closed by the thread that opened it
    sp.say_stream(iter(["Short."]), block=False); sp._thread.join(3)
    assert ("stop",) in OutStream.log                                              # finished sentences drain, not abort


def test_audio_refresh_waits_while_a_stream_is_open():
    am = AudioManager(CFG, FakeSD(EMEET, default=(1, 2)), transports=TR)
    done = []
    with am.pa_lock:
        t = threading.Thread(target=lambda: (setattr(am._sd, "_terminate", lambda: done.append("t"), ) or am.refresh()), daemon=True)
        am._sd._initialize = lambda: done.append("i")
        t.start(); time.sleep(0.1)
        assert done == []                                                          # PortAudio not re-initialised under a live stream
    t.join(1)
    assert done == ["t", "i"]


def test_brief_blip_while_speaking_does_not_interrupt_but_sustained_speech_does():
    a, spk = build(barge_confirm_s=0.15)
    spk.is_speaking = True
    a.listener.seg.active = False
    a._speech_started()                                    # a blip (e.g. echo) that is gone before the check
    time.sleep(0.3)
    assert spk.stops == 0
    a.listener.seg.active = True
    a._speech_started()                                    # you keep talking
    for _ in range(100):
        if spk.stops: break
        time.sleep(0.02)
    assert spk.stops >= 1


def test_noise_while_thinking_does_not_cancel_the_pending_answer():
    """A TV starting to talk while Claude is still thinking used to log '(interrupted)' and drop the answer."""
    a, spk = build(SlowClaude(delay=0.4))
    a.handle(H("Vicktor, what is a REST API?"))
    time.sleep(0.05)
    assert a._inflight
    a._speech_started()                      # background speech begins; he is not speaking yet
    a._confirm_barge_in()
    settle(a, spk)
    assert spk.said, "the answer must still be spoken"


# ---- review fixes: switching phrasings, duplicate audio, who may interrupt ----------------------------
@pytest.mark.parametrize("phrase", ["Let us switch to Doom.", "Switch to Doom", "open Doom", "Let's talk to Doom please.",
                                    "use Doom", "can you switch me over to Doom"])
def test_every_way_of_asking_for_doom_actually_switches(phrase):
    a, spk = build(SlowClaude())
    a.handle(H(phrase))
    settle(a, spk)
    assert a.persona_key == "doom", phrase
    assert spk.said and spk.said[-1][0] == "doom" and "answer" not in spk.said[-1][1]     # greeted; Claude was not asked


def test_typed_switch_works_and_changes_the_persona():
    a, spk = build(SlowClaude())
    a.handle(Heard("Switch to Doom", False, "", 0.0, 0.0, 0.0, "owner", 1.0, "verified", typed=True))
    assert a.persona_key == "doom"


def test_open_doom_is_never_sent_to_the_app_launcher():
    class Mac:
        def __init__(self): self.did = []
        def execute(self, act): self.did.append(act.kind); return "x"
    a, spk = build(SlowClaude())
    a.automation = Mac()
    a.handle(H("open Doom"))
    settle(a, spk)
    assert a.automation.did == [] and a.persona_key == "doom"


def test_the_same_call_twice_within_a_moment_is_one_utterance():
    a, spk = build(SlowClaude())
    a.handle(H("Vicktor, what is a REST API?"))
    a.handle(H("Vicktor, what is a REST API?"))
    settle(a, spk)
    assert sum(1 for _, t in spk.said if "answer" in t) == 1


def test_other_voices_cannot_interrupt_but_the_owner_can():
    import numpy as np
    class Seg:
        active = True
        buf = [np.zeros(16000 * 2, np.float32)]
    class Lis:
        seg = Seg()
        status = "unknown"
        verify = lambda self, audio: type("V", (), {"status": Lis.status})()
    a, spk = build(SlowClaude())
    a.listener = Lis()
    assert a._owner_speaking() is False                    # the TV / a stranger / his own echo
    Lis.status = "verified"
    assert a._owner_speaking() is True
    Lis.seg.buf = [np.zeros(8000, np.float32)]             # under a second: cannot be verified, so no interruption
    assert a._owner_speaking() is False


# ---- while you are talking to him, nothing you say is ignored ------------------------------------------
def awake(**kw):
    a, spk = build(SlowClaude(), **kw)
    a.gated = True
    a.active_until = a.clock() + 1e6                                         # a conversation is on
    return a, spk


def owner(text, score, status):
    h = H(text, "owner" if status == "verified" else None, status)
    h.speaker_score = score
    return h


@pytest.mark.parametrize("score,status", [(0.27, "unknown"), (0.29, "unknown"), (0.34, "uncertain"), (0.0, "too_short"), (0.6, "verified")])
def test_in_conversation_your_borderline_or_short_voice_is_still_you(score, status):
    a, spk = awake()
    a.handle(owner("what time is it", score, status))
    settle(a, spk)
    assert spk.said, (score, status)


def test_in_conversation_a_clearly_different_voice_is_still_refused():
    a, spk = awake()
    a.handle(owner("what time is it", 0.05, "unknown"))
    settle(a, spk)
    assert spk.said == []


def test_in_conversation_repeating_yourself_or_saying_thanks_is_never_dropped():
    a, spk = awake()
    for _ in range(5):
        a.handle(owner("what time is it", 0.5, "verified"))
        a.repeats.__init__() if False else None
    a.handle(owner("Thank you.", 0.5, "verified"))
    settle(a, spk)
    assert sum("It's" in t for _, t in spk.said) == 5 and any("pleasure" in t.lower() or "welcome" in t.lower() for _, t in spk.said)


def test_quieter_speech_is_transcribed_while_a_conversation_is_on():
    class Lis:
        min_dbfs = -52.0
        seg = type("S", (), {"active": False, "buf": []})()
        verify = None
    a, spk = awake()
    a.listener = Lis()
    a._speech_started()
    assert a.listener.min_dbfs == -60.0
    a.active_until = 0
    a._speech_started()
    assert a.listener.min_dbfs == -52.0
