"""Speech fidelity: silence and noise never become words, every utterance has its own id, the title is used sparingly."""
from types import SimpleNamespace as NS

import numpy as np

from backend.intelligence.address import AddressPolicy
from backend.intelligence.response_generator import Responder
from backend.voice.listener import Listener
from backend.voice.speech_to_text import VOCAB, WhisperSTT, audio_stats, prompt_only


def seg(text, nsp=0.05, lp=-0.3, comp=1.2):
    return NS(text=text, no_speech_prob=nsp, avg_logprob=lp, compression_ratio=comp)


class FakeModel:
    def __init__(self, segs):
        self.segs, self.kwargs = segs, {}
    def transcribe(self, audio, **kw):
        self.kwargs = kw
        return iter(self.segs), NS(language="en")


def stt_with(segs, prompt="", big=None):
    s = object.__new__(WhisperSTT)
    s.language, s.retry_below, s.second_name, s.prompt, s.short_clip_s = "en", 0.72, "small.en", prompt, 3.0
    s.th = {"no_speech": 0.6, "logprob": -1.0, "compression": 2.4, "low": 0.5}
    s.model, s.big, s.multi, s.multilingual = FakeModel(segs), big, None, False
    return s


AUDIO = (np.random.default_rng(0).normal(0, 0.05, 16000)).astype(np.float32)


# ------------------------------------------------------------ nothing from nothing
def test_silence_that_the_model_fills_with_words_is_rejected():
    for words in ("VAPT, API.", "Thank you.", "More things.", "You"):
        tr = stt_with([seg(words, nsp=0.86, lp=-0.9)]).transcribe(AUDIO)      # the numbers measured on the real mic's silence
        assert tr.text == "" and tr.quality == "rejected" and tr.reasons, words


def test_real_speech_measured_in_the_same_room_is_kept():
    tr = stt_with([seg("Hello, Vicktor.", nsp=0.04, lp=-0.35)]).transcribe(AUDIO)
    assert tr.text == "Hello, Vicktor." and tr.quality == "ok" and tr.confidence > 0.6


def test_no_priming_prompt_by_default_so_the_model_cannot_continue_it():
    s = stt_with([seg("Hello.")])
    s.transcribe(AUDIO)
    assert s.model.kwargs["initial_prompt"] is None
    s2 = stt_with([seg("Hello.")], prompt="Vicktor, Doom")
    s2.transcribe(AUDIO)
    assert s2.model.kwargs["initial_prompt"] == "Vicktor, Doom"


def test_text_made_only_of_prompt_words_is_never_accepted():
    assert prompt_only("VAPT, API.", VOCAB) and prompt_only("VAPT, API, GitHub Code.", VOCAB)
    assert not prompt_only("Hello, Vicktor.", "") and not prompt_only("open the garage door now please", VOCAB)
    tr = stt_with([seg("VAPT, API.", nsp=0.1, lp=-0.4)], prompt=VOCAB).transcribe(AUDIO)
    assert tr.text == "" and tr.quality == "rejected"


def test_loops_punctuation_only_and_very_unsure_segments_are_dropped():
    assert stt_with([seg(". . .")]).transcribe(AUDIO).text == ""
    assert stt_with([seg("we we we we we we", comp=3.1)]).transcribe(AUDIO).text == ""
    assert stt_with([seg("mumble", nsp=0.4, lp=-1.2)]).transcribe(AUDIO).text == ""
    mixed = stt_with([seg("Hello Vicktor", nsp=0.05, lp=-0.3), seg("Thank you.", nsp=0.9, lp=-1.0)]).transcribe(AUDIO)
    assert mixed.text == "Hello Vicktor"                                      # junk after real speech is cut, speech kept


def test_unsure_speech_is_marked_low_so_he_asks_instead_of_guessing():
    tr = stt_with([seg("I love Vicktor", nsp=0.1, lp=-0.95)]).transcribe(AUDIO)
    assert tr.quality == "low" and tr.confidence < 0.5


def test_when_two_models_disagree_and_neither_is_sure_it_is_flagged():
    big = stt_with([seg("Hello Vicktor", nsp=0.1, lp=-0.55)]).model
    s = stt_with([seg("I love Vicktor", nsp=0.1, lp=-0.6)], big=big)
    tr = s.transcribe(AUDIO)
    assert tr.models_agree is False and tr.quality == "low"
    s2 = stt_with([seg("Hello Vicktor", nsp=0.05, lp=-0.2)], big=stt_with([seg("Hello Vicktor", nsp=0.05, lp=-0.2)]).model)
    s2.short_clip_s = 3.0                                    # opt-in: always compare on short clips
    t2 = s2.transcribe(AUDIO)
    assert t2.models_agree is True and t2.quality == "ok"


def test_audio_stats_report_what_the_mic_delivered():
    st = audio_stats(np.array([0.0, 1.0, -1.0, 0.5] * 4000, dtype=np.float32))
    assert st["clipped"] > 0.4 and st["peak"] == 1.0 and st["seconds"] == 1.0
    assert audio_stats(np.zeros(0, dtype=np.float32))["rms_dbfs"] <= -100


# ------------------------------------------------------------ utterance ids and what reaches the assistant
def listener(stt):
    heard, reports = [], []
    ls = Listener(NS(), stt, None, heard.append, lambda t: None, min_dbfs=-90.0)
    ls.on_utterance = reports.append
    return ls, heard, reports


def test_every_utterance_gets_its_own_id_and_rejected_clips_never_reach_the_assistant():
    ls, heard, reports = listener(stt_with([seg("Thank you.", nsp=0.9, lp=-1.0)]))
    ls.process_audio(AUDIO)
    assert heard == [] and reports[0]["outcome"] == "rejected" and reports[0]["id"] == "u1" and "no-speech" in reports[0]["reason"]
    ls.stt = stt_with([seg("Hello, Vicktor.", nsp=0.02, lp=-0.3)])
    ls.process_audio(AUDIO)
    ls.process_audio(AUDIO)
    assert [r["id"] for r in reports] == ["u1", "u2", "u3"] and [h.utt_id for h in heard] == ["u2", "u3"]
    assert heard[0].text == "Hello, Vicktor." and heard[0].audio["seconds"] == 1.0 and heard[0].quality == "ok"
    assert ls.stats == {"heard": 2, "rejected": 1, "low": 0} and reports[-1]["stats"]["rejected"] == 1


def test_a_doubtful_transcript_is_handed_on_as_unsure():
    ls, heard, _ = listener(stt_with([seg("I love Vicktor", nsp=0.1, lp=-0.95)]))
    ls.process_audio(AUDIO)
    assert heard[0].quality == "low" and heard[0].stt_conf <= 0.3


def test_too_quiet_audio_is_reported_not_transcribed():
    ls, heard, reports = listener(stt_with([seg("Hello")]))
    ls.min_dbfs = -40.0
    ls.process_audio(AUDIO * 0.0001)
    assert heard == [] and reports[0]["outcome"] == "ignored" and "too quiet" in reports[0]["reason"]


# ------------------------------------------------------------ the title
def test_the_title_is_spoken_at_a_greeting_and_then_only_now_and_then():
    t = [1000.0]
    p = AddressPolicy("Master Vishnu", every=10, clock=lambda: t[0])
    outs = []
    for _ in range(25):
        p.new_reply()
        outs.append(p.clean("Certainly, Master Vishnu. It's three o'clock."))
    used = [i for i, o in enumerate(outs) if "Master Vishnu" in o]
    assert used[0] == 0 and used == [0, 10, 20]
    assert outs[1] == "Certainly. It's three o'clock."


def test_title_removal_handles_every_position():
    p = AddressPolicy("Master Vishnu", every=10)
    p.mark()
    for text, want in [("Master Vishnu, the build passed.", "The build passed."), ("Yes, Master Vishnu?", "Yes?"),
                       ("Understood, Master Vishnu. Opening it, Master Vishnu.", "Understood. Opening it."),
                       ("No title here.", "No title here.")]:
        p.new_reply()
        assert p.clean(text) == want


def test_a_long_silence_makes_a_greeting_natural_again():
    t = [0.0]
    p = AddressPolicy("Master Vishnu", every=10, idle_s=1800, clock=lambda: t[0])
    p.new_reply(); assert p.clean("Hello, Master Vishnu.").endswith("Master Vishnu.")
    p.new_reply(); assert "Master" not in p.clean("Sure, Master Vishnu.")
    t[0] += 3600
    p.new_reply(); assert "Master Vishnu" in p.clean("Welcome back, Master Vishnu.")


class Talker:
    def stream(self, model, system, messages):
        self.system = system
        yield "Sure, Master Vishnu. "
        yield "That works, Master Vishnu."
    def cancel(self): pass


def test_claude_that_says_the_title_every_time_is_trimmed_to_a_rare_use():
    r = Responder("claude-haiku-5-5", client=Talker(), address_as="Master Vishnu")
    said = [" ".join(r.reply_stream(f"question {i} about networking")) for i in range(12)]
    assert sum("Master Vishnu" in s for s in said) == 2 and said[0].count("Master Vishnu") == 1
    assert "only rarely" not in r.client.system and "Do not use it in ordinary replies" in r.client.system


def test_canned_phrases_stop_repeating_the_title():
    r = Responder("claude-haiku-5-5", persona="vicktor", address_as="Master Vishnu")
    outs = [r.phrase("ack", "Right away{a}.") for _ in range(12)]
    assert sum("Master Vishnu" in o for o in outs) <= 2 and outs[0].endswith("Master Vishnu.")
    no_title = Responder("claude-haiku-5-5", persona="vicktor")
    assert no_title.phrase("ack", "Right away{a}.") == "Right away."
