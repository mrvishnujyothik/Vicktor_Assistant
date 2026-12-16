import subprocess

import pytest

from backend.intelligence import response_generator as rg
from backend.intelligence.claude_cli import ClaudeCodeClient, model_alias
from backend.intelligence.response_generator import Responder


class Run:
    def __init__(self, out="Blue light scatters most.\n", code=0):
        self.calls, self.out, self.code = [], out, code

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, self.code, stdout=self.out, stderr="boom")


def test_model_alias():
    assert [model_alias(m) for m in ("claude-opus-5-5", "claude-haiku-5-5", "claude-sonnet-5-5")] == ["opus", "haiku", "sonnet"]


def test_cli_call_uses_subscription_and_no_tools(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    r = Run(); c = ClaudeCodeClient(run=r)
    out = c.messages.create(model="claude-haiku-5-5", system="Be brief.", max_tokens=300,
                            messages=[{"role": "user", "content": "why is the sky blue"}])
    cmd, kw = r.calls[0]
    assert out.content[0].text == "Blue light scatters most." and out.content[0].type == "text"
    assert cmd[:3] == ["claude", "-p", "--no-session-persistence"]
    assert cmd[cmd.index("--model") + 1] == "haiku" and cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--system-prompt") + 1] == "Be brief."
    assert "ANTHROPIC_API_KEY" not in kw["env"]            # the zero-credit API key must not override the login
    assert kw["input"] == "why is the sky blue"


def test_history_is_included_and_failures_raise():
    r = Run(); c = ClaudeCodeClient(run=r)
    c.create("opus", "s", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                           {"role": "user", "content": "and now?"}])
    sent = r.calls[0][1]["input"]
    assert "User: hi" in sent and "Assistant: hello" in sent and sent.endswith("User: and now?")
    with pytest.raises(RuntimeError):
        ClaudeCodeClient(run=Run(code=1)).create("haiku", "s", [{"role": "user", "content": "x"}])


def test_responder_prefers_subscription_cli_over_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    monkeypatch.setattr(rg.shutil, "which", lambda n: "/usr/bin/claude")
    assert "subscription" in Responder().brain_name
    monkeypatch.setattr(rg.shutil, "which", lambda n: None)
    assert Responder(brain="api").brain_name == "Anthropic API"
    assert not Responder(brain="cli").uses_claude


def test_failure_is_spoken_not_raised(monkeypatch):
    r = Responder(client=ClaudeCodeClient(run=Run(code=1)), persona="vicktor")
    assert "couldn't reach Claude" in r.reply("explain relativity")
