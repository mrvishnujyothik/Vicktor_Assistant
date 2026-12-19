from backend.voice import providers


def test_retry_threshold_and_threads_reach_the_recogniser(monkeypatch):
    seen = {}

    class Fake:
        def __init__(self, model, **kw):
            seen.update(kw)

    monkeypatch.setattr("backend.voice.speech_to_text.WhisperSTT", Fake)
    providers._faster_whisper({"stt_retry_below": 0.5, "stt_cpu_threads": 8}, "base.en")
    assert seen["retry_below"] == 0.5 and seen["cpu_threads"] == 8


def test_defaults_are_unchanged_when_not_configured(monkeypatch):
    seen = {}

    class Fake:
        def __init__(self, model, **kw):
            seen.update(kw)

    monkeypatch.setattr("backend.voice.speech_to_text.WhisperSTT", Fake)
    providers._faster_whisper({}, "base.en")
    assert seen["retry_below"] == 0.72 and seen["cpu_threads"] == 0
