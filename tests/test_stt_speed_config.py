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


def test_mlx_adapter_matches_faster_whisper_shape(monkeypatch):
    import sys
    import types
    import numpy as np
    from backend.voice.speech_to_text import MlxWhisper

    fake = types.SimpleNamespace(transcribe=lambda audio, **kw: {
        "language": "en", "segments": [{"text": " Hello Victor.", "avg_logprob": -0.2, "no_speech_prob": 0.01, "compression_ratio": 1.1}]})
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
    segs, info = MlxWhisper("x").transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=3, vad_filter=False)
    seg = list(segs)[0]
    assert seg.text.strip() == "Hello Victor." and seg.avg_logprob == -0.2 and info.language == "en"


def test_second_opinion_falls_back_to_cpu_when_mlx_is_missing(monkeypatch):
    import sys
    import types
    from backend.voice import speech_to_text as st

    monkeypatch.setitem(sys.modules, "mlx_whisper", None)            # import fails
    cpu = object()
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=lambda *a, **k: cpu))
    obj = st.WhisperSTT.__new__(st.WhisperSTT)
    obj.second_mlx, obj.cpu_threads, obj.big = "mlx-community/whisper-small.en-mlx", 0, None
    obj._load_big("small.en")
    assert obj.big is cpu and obj.second_backend == "cpu"
