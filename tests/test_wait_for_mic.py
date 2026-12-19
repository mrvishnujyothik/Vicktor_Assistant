from backend.voice.audio_manager import AudioManager


class FakeDev:
    name = "EMEET"


def make(devs_over_time):
    am = AudioManager.__new__(AudioManager)
    state = {"i": 0}
    am.input_device = lambda: devs_over_time[min(state["i"], len(devs_over_time) - 1)]
    am.refresh = lambda: state.__setitem__("i", state["i"] + 1)
    return am


def test_returns_immediately_when_mic_present():
    am = make([FakeDev()])
    assert am.wait_for_input(sleep=lambda s: None).name == "EMEET"


def test_waits_until_mic_is_plugged_in():
    am = make([None, None, FakeDev()])
    waits = []
    dev = am.wait_for_input(on_wait=waits.append, sleep=lambda s: None)
    assert dev.name == "EMEET" and len(waits) == 2


def test_timeout_returns_none():
    am = make([None])
    assert am.wait_for_input(timeout=6, poll=2, sleep=lambda s: None) is None
