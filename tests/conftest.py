import pytest


@pytest.fixture(autouse=True)
def offline_brain(monkeypatch):
    """Tests must never reach a real Claude (CLI or API): hide the CLI and any key unless a test opts in."""
    from backend.intelligence import response_generator as rg
    monkeypatch.setattr(rg.shutil, "which", lambda name: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
