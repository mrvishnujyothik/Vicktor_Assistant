"""Human conversation behaviour: speech patterns, corrections, interruptions, topics, references, state machine."""
import time

from backend.api.events import EventBus
from backend.api.metrics import Metrics
from backend.intelligence.conversation import ConversationStateMachine, SpeechPatternProcessor, speech_ready
from tests.test_responsiveness import H, build, settle

P = SpeechPatternProcessor()


class Spy:
    """Records what Claude is actually sent, including the private conversation note."""
    def __init__(self, delay=0.0, parts=("Sure thing. ", "Anything else?")):
        self.sent, self.delay, self.parts, self.cancelled = [], delay, parts, 0
    def stream(self, model, system, messages):
        self.sent.append(messages[-1]["content"])
        time.sleep(self.delay)
        for p in self.parts:
            yield p
    def cancel(self): self.cancelled += 1


def talk(spy=None, bus=False, **cfg):
    spy = spy or Spy()
    a, spk = build(spy, strict_activation=False, **cfg)
    if bus:
        a.bus = EventBus()
        a.metrics = Metrics()
    a.active_until = a.clock() + 1e6
    return a, spk, spy


def ask(a, spk, text):
    a.handle(H(text)); settle(a, spk); time.sleep(0.1)


# ------------------------------------------------------------------- speech patterns (pure)
def test_fillers_and_stutters_are_removed_but_emphasis_is_kept():
    assert P.process("Um, so, uh, can you open Safari").text == "can you open Safari"
    assert P.process("the the problem is here").text == "the problem is here"
    c = P.process("I really, really need this.")
    assert c.text == "I really, really need this." and c.emphasis
    assert P.process("hmm").text == "" and P.process("Um...").text.strip(". ") == ""


def test_self_corrections_keep_the_final_instruction_and_remember_what_was_taken_back():
    cases = {"Open Chrome. No, wait, open Safari.": ("open Safari.", "Open Chrome"),
             "Schedule it for Monday... actually Tuesday.": ("Schedule it for Tuesday", "Monday"),
             "Send it to John... sorry, I meant James.": ("Send it to James", "John"),
             "Make the design blue, no black and gold": ("Make the design black and gold", "blue"),
             "Let's use Python. Actually, TypeScript would be better.": ("Let's use TypeScript", "Python"),
             "Open the Chrome browser, I mean Safari": ("Open the Safari", "Chrome browser")}
    for said, (final, old) in cases.items():
        c = P.process(said)
        assert c.text == final and old in c.superseded and c.corrected, (said, c)
    for plain in ("I actually like this because it works well for me", "I have no idea, no problem"):
        assert not P.process(plain).corrected, plain


def test_false_start_follows_the_final_intention_and_defers_the_abandoned_one():
    c = P.process("Can you create a... actually, before that, check my project.")
    assert c.text == "check my project." and c.deferred == ["Can you create a"]
    c = P.process("I want to create a dashboard with—wait, no, let's first fix the backend.")
    assert c.text == "let's first fix the backend." and c.deferred


def test_unfinished_sentences_are_flagged_and_finished_ones_are_not():
    for s in ("Can you open...", "What if we", "I was thinking about", "tell me about the plan and"):
        assert P.process(s).incomplete, s
    for s in ("Can you open Safari?", "don't talk until I call you", "what time is it", "turn it on"):
        assert not P.process(s).incomplete, s


def test_hold_resume_complaint_and_topic_change_are_recognised():
    assert P.process("Wait.").hold and P.process("hold on").hold and P.process("one second").hold
    assert P.process("go ahead").resume and P.process("Let's continue what we were doing.").resume
    assert P.process("No, no, that's not what I meant.").complaint and P.process("I already told you that").complaint
    c = P.process("Forget that for now. What's the weather?")
    assert c.topic_change and c.text == "What's the weather?" and c.kind == "change_topic"
    assert P.process("Where exactly?").kind == "clarify"


def test_kannada_english_mixed_speech_is_left_untouched():
    s = "Vicktor, ivattu nanna API project ge help maadu please"
    assert P.process(s).text == s


def test_speech_ready_never_reads_markdown_urls_or_code_aloud():
    out = speech_ready("**Done.** See https://example.com/a/b and `ls` then:\n```py\nx=1\n```\n- item one\n- item two")
    assert "*" not in out and "http" not in out and "x=1" not in out and "```" not in out
    assert "a link" in out and "on your screen" in out and "item one" in out


# ------------------------------------------------------------------- through the assistant
def test_unfinished_sentence_waits_for_the_rest_and_is_answered_once():
    a, spk, spy = talk()
    a.handle(H("Can you open...")); time.sleep(0.1)
    assert spy.sent == [] and spk.said == []                        # never acted on, never answered
    ask(a, spk, "the settings page")
    assert len(spy.sent) == 1 and "open" in spy.sent[0] and "settings page" in spy.sent[0]


def test_a_short_stub_followed_by_silence_asks_once_then_stays_quiet():
    a, spk, spy = talk()
    a.handle(H("What if we")); time.sleep(0.7)
    assert spy.sent == [] and [t for _, t in spk.said] == ["Go on, I'm listening."]
    a.handle(H("What if we")); time.sleep(0.7)
    assert [t for _, t in spk.said].count("Go on, I'm listening.") == 1       # not nagging


def test_hesitation_sounds_get_no_reply_and_do_not_end_the_conversation():
    a, spk, spy = talk()
    for s in ("Hmm.", "Um...", "uh"):
        a.handle(H(s))
    time.sleep(0.3)
    assert spy.sent == [] and spk.said == [] and a.active_until > a.clock()


def test_correction_reaches_claude_as_the_final_instruction_with_what_was_taken_back():
    a, spk, spy = talk()
    ask(a, spk, "Send it to John... sorry, I meant James.")
    assert "Send it to James" in spy.sent[0] and "took back: 'John'" in spy.sent[0] and "Send it to John" not in spy.sent[0].split("]")[-1]


def test_false_start_is_not_executed_and_is_remembered():
    a, spk, spy = talk()
    ask(a, spk, "Can you create a... actually, before that, check my project.")
    assert spy.sent[0].endswith("check my project.") and "abandoned or postponed: 'Can you create a'" in spy.sent[0]


def test_interrupting_mid_answer_makes_a_short_follow_up_mean_what_was_just_said():
    a, spk, spy = talk()
    ask(a, spk, "How do I configure the audio input?")
    a.conv.reply_start(); a.conv.assistant_sentence("You can configure this through the settings.")
    a._interrupt()                                                            # you talked over him
    ask(a, spk, "Where exactly?")
    assert "interrupted mid-answer" in spy.sent[-1] and "through the settings" in spy.sent[-1]
    assert a.sm.history[-1][2] in ("LISTENING", "CLAUDE_PROCESSING", "INTENT_RESOLUTION", "RESPONSE_STREAMING", "SPEAKING", "IDLE")


def test_topic_change_sets_the_old_task_aside_and_resuming_brings_it_back():
    a, spk, spy = talk()
    ask(a, spk, "Help me build the audio architecture for the assistant.")
    ask(a, spk, "Forget that for now. What's the weather?")
    assert spy.sent[-1].endswith("What's the weather?") and "set aside" in spy.sent[-1] and "audio architecture" in spy.sent[-1]
    assert a.conv.summary()["suspended"] and "audio architecture" in a.conv.summary()["suspended"][0]
    ask(a, spk, "Let's continue what we were doing.")
    assert a.conv.topic.title.startswith("Help me build the audio architecture")
    assert [t for t in a.conv.summary()["suspended"]] == ["What's the weather"]                  # the side question is the one set aside now
    assert "set aside" in spy.sent[-1] or "topic: 'Help me build" in spy.sent[-1]


def test_references_like_that_and_it_point_at_the_last_statement():
    a, spk, spy = talk(Spy(parts=("Here is the intro paragraph for your video. ",)))
    ask(a, spk, "Write an intro for my video about the assistant.")
    ask(a, spk, "Make that shorter.")
    assert "most likely means: your last statement, 'Here is the intro paragraph for your video.'" in spy.sent[-1]


def test_a_repeated_preference_is_flagged_so_it_is_not_asked_again():
    a, spk, spy = talk()
    ask(a, spk, "I prefer Python over JavaScript for backends.")
    assert "more than once" not in spy.sent[-1]
    ask(a, spk, "Remember, I prefer Python over JavaScript for backends.")
    assert "stated more than once" in spy.sent[-1] and "python over javascript" in spy.sent[-1]


def test_decisions_and_rejections_are_carried_in_a_compact_note():
    a, spk, spy = talk()
    ask(a, spk, "Let's use TypeScript for the dashboard.")
    ask(a, spk, "We should skip the vector database for now.")
    ask(a, spk, "What did we pick?")
    assert "decided so far: Let's use TypeScript for the dashboard" in spy.sent[-1] and "ruled out: skip the vector database" in spy.sent[-1]
    assert len(spy.sent[-1]) < 1200                                           # a note, never the whole conversation


def test_complaint_is_passed_on_so_he_owns_the_miss_instead_of_asking_again():
    a, spk, spy = talk()
    ask(a, spk, "I've told you three times, use Python for the backend.")
    assert "repeating something they already told you" in spy.sent[-1]


def test_wait_silences_him_and_go_ahead_with_nothing_pending_just_invites_you_on():
    a, spk, spy = talk()
    a.handle(H("Wait.")); time.sleep(0.2)
    assert spy.sent == [] and spk.said == [] and a.active_until > a.clock() + 100
    a.handle(H("go ahead")); time.sleep(0.2)
    assert [t for _, t in spk.said] == ["Go on, I'm listening."] and spy.sent == []


def test_audio_device_change_keeps_the_conversation_and_is_labelled_temporary():
    a, spk, spy = talk()
    ask(a, spk, "Help me plan the voice diary feature.")
    title = a.conv.topic.title
    a.am.emit("fallback", side="output", failed="AirPods Pro", to="Mac mini Speakers")
    time.sleep(0.1)
    ask(a, spk, "Okay, what is the first step?")
    assert a.conv.topic.title == title and "audio just changed (temporary, not a preference)" in spy.sent[-1]


def test_every_turn_tells_claude_the_time_so_it_never_claims_it_cannot_know():
    a, spk, spy = talk()
    ask(a, spk, "How long have we been talking about this?")
    assert "local time " in spy.sent[-1] and ("AM" in spy.sent[-1] or "PM" in spy.sent[-1])


def test_repeated_interruptions_do_not_pile_up_stale_speech():
    a, spk, spy = talk(Spy(delay=0.3, parts=("Answer to the latest question one. ", "And the second sentence of it.")), filler_delay_s=5)
    for q in ("Explain the first idea in detail please.", "No wait, explain the second idea.", "Actually the third idea instead.", "Hmm, just the fourth idea."):
        a.handle(H(q)); time.sleep(0.05)
    settle(a, spk); time.sleep(0.6)
    assert len(spy.sent) == 4 and spy.cancelled >= 3
    assert len(spk.said) == 2                                                  # only the newest request was ever spoken


def test_emergency_stop_marks_the_cut_off_reply_and_interruption_is_measured():
    a, spk, spy = talk(Spy(delay=0.4), bus=True)
    a.handle(H("Explain how the internet works in detail."))
    time.sleep(0.1)
    a.go_silent()
    notes = [e for e in a.bus.history if e["type"] == "note"]
    assert notes and notes[-1]["text"].startswith("Stopped") and notes[-1]["level"] == "warn"
    a.conv.reply_start(); a.conv.assistant_sentence("Half a sentence")
    a._barge_t0 = a.clock() - 0.35
    a._interrupt()
    assert a.metrics.summary()["stages"]["barge_in"]["n"] == 1 and a.metrics.summary()["stages"]["stop_call"]["n"] == 1
    assert any(e["text"].startswith("Interrupted") for e in a.bus.history if e["type"] == "note")


def test_switch_to_vista_is_a_mishearing_of_vicktor_not_an_app():
    a, spk, spy = talk()
    a.handle(H("Switch to Doom.")); time.sleep(0.1)
    a.handle(H("Switch to Vista.")); time.sleep(0.1)
    assert a.persona_key == "vicktor" and spy.sent == []


# ------------------------------------------------------------------- state machine
def test_state_machine_interrupt_is_immediate_from_any_state_and_audio_recovery_returns():
    sm = ConversationStateMachine()
    sm.go("SPEAKING", "x")
    sm.interrupt()
    assert sm.state == "LISTENING" and [b for _, a, b, _ in sm.history][-3:] == ["USER_INTERRUPTION", "CONTEXT_RECONCILIATION", "LISTENING"]
    sm.go("CLAUDE_PROCESSING"); sm.go("AUDIO_RECOVERY", "usb lost")
    assert sm.go("SPEAKING") is False and sm.state == "AUDIO_RECOVERY"       # nothing proceeds while the audio is down
    sm.audio_restored()
    assert sm.state != "AUDIO_RECOVERY"


# ------------------------------------------------------------------- tester findings
def test_memory_keeps_your_capitalisation_and_finds_substrings():
    from backend.automation.intents import parse
    from backend.memory.store import MemoryStore
    a = parse("Remember the idea: QAkeep needs a Vicktor dashboard.")
    assert a.kind == "remember" and a.params["text"] == "QAkeep needs a Vicktor dashboard"
    import tempfile, pathlib
    m = MemoryStore(pathlib.Path(tempfile.mkdtemp()) / "m.db")
    m.add(a.params["text"])
    assert m.search("QA") and m.search("keep") and m.search("dashboards")
    assert parse("correct memory 3 to Vicktor uses Claude Code").params["text"] == "Vicktor uses Claude Code"


def test_device_history_says_what_changed_and_keeps_more_than_twelve_entries():
    a, spk, spy = talk()
    for i in range(30):
        a.am.emit("device_connected", name=f"Dev {i}")
    assert len(a.am.status()["events"]) == 30
    a.am.set_selection("manual", "EMEET OfficeCore M1A", "Mac mini Speakers")
    last = a.am.status()["events"][-1]
    assert last["kind"] == "selection" and last["mode"] == "manual" and last["input"] == "EMEET OfficeCore M1A" and last["output"] == "Mac mini Speakers"
