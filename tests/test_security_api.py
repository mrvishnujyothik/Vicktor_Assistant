"""Attack-style tests against the local console API."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.api.events import EventBus
from backend.api.server import create_app
from tests.test_api import Ctl, H, TOKEN


@pytest.fixture
def env(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "index.html").write_text("<html>ui</html>")
    (tmp_path.parent / "secret.txt").write_text("TOP SECRET")
    ctl = Ctl()
    return TestClient(create_app(EventBus(), ctl, TOKEN, dist=tmp_path)), ctl, tmp_path


ROUTES = [("get", "/api/snapshot"), ("post", "/api/stop"), ("post", "/api/mute"), ("post", "/api/persona"),
          ("post", "/api/confirm"), ("post", "/api/say")]


@pytest.mark.parametrize("method,path", ROUTES)
def test_every_control_route_refuses_without_a_token(env, method, path):
    c, ctl, _ = env
    kw = {} if method == "get" else {"json": {}}
    assert getattr(c, method)(path, **kw).status_code == 401
    assert ctl.calls == []


@pytest.mark.parametrize("bad", ["", "x", TOKEN[:-1], TOKEN + "x", TOKEN.upper(), "Ünïcode-tøken", "a" * 5000, "%00", "tok\x00en"])
def test_wrong_tokens_are_401_never_a_server_error(env, bad):
    c, ctl, _ = env
    try:
        r = c.post("/api/stop", headers={"X-Vicktor-Token": bad})
    except Exception as e:                                          # an unencodable header is rejected by the client itself
        assert "encode" in str(e).lower() or "ascii" in str(e).lower() or "latin" in str(e).lower()
        return
    assert r.status_code == 401 and ctl.calls == []


def test_websocket_rejects_missing_wrong_and_foreign_origin(env):
    c, _, _ = env
    for url, headers, code in [("/ws", {}, 4401), ("/ws?token=nope", {}, 4401),
                               (f"/ws?token={TOKEN}", {"origin": "http://evil.example"}, 4403),
                               (f"/ws?token={TOKEN}", {"origin": "http://127.0.0.1.evil.example"}, 4403)]:
        with c.websocket_connect(url, headers=headers) as ws:
            with pytest.raises(WebSocketDisconnect) as e:
                ws.receive_text()
            assert e.value.code == code, url


@pytest.mark.parametrize("origin", ["http://evil.example", "https://localhost.evil.example", "http://127.0.0.1.evil.example", "null"])
def test_foreign_origins_cannot_drive_the_api_even_with_the_token(env, origin):
    c, ctl, _ = env
    assert c.post("/api/stop", headers={**H, "Origin": origin}).status_code == 403
    assert ctl.calls == []


def test_dns_rebinding_host_is_refused(env):
    c, ctl, _ = env
    r = c.post("/api/stop", headers={**H, "Origin": "http://localhost", "Host": "evil.example"})
    assert r.status_code == 403 and ctl.calls == []


@pytest.mark.parametrize("path", ["/assets/../../secret.txt", "/assets/%2e%2e/%2e%2e/secret.txt", "/assets/..%2f..%2fsecret.txt",
                                  "/%2e%2e/secret.txt", "//etc/passwd", "/assets//etc/passwd"])
def test_static_files_cannot_escape_the_ui_folder(env, path):
    c, _, _ = env
    r = c.get(path)
    assert "TOP SECRET" not in r.text and "root:" not in r.text


def test_bodies_are_validated_and_bounded(env):
    c, ctl, _ = env
    assert c.post("/api/say", headers=H, json={"text": "x" * 601}).status_code in (400, 413, 422)
    assert c.post("/api/say", headers=H, json={"text": "   "}).status_code in (400, 422)
    assert c.post("/api/say", headers=H, json={"text": 123}).status_code == 422
    assert c.post("/api/persona", headers=H, json={"persona": "root"}).status_code in (400, 422)
    assert c.post("/api/mute", headers=H, json={"muted": "maybe"}).status_code == 422
    assert c.post("/api/say", headers=H, content=b"{not json", ).status_code == 422
    assert ctl.calls == []


def test_docs_and_schema_endpoints_are_not_exposed(env):
    c, _, _ = env
    for p in ("/docs", "/redoc", "/openapi.json"):
        assert c.get(p).status_code == 404


def test_health_reveals_nothing_sensitive(env):
    c, _, _ = env
    body = c.get("/api/health").text
    assert TOKEN not in body and set(c.get("/api/health").json()) <= {"ok", "version", "started"}


def test_responses_do_not_leak_the_token_or_paths(env):
    c, _, tmp = env
    r = c.get("/api/snapshot", headers=H)
    assert TOKEN not in r.text and str(tmp) not in r.text


def test_non_ascii_header_bytes_are_a_clean_401_not_a_crash(env):
    c, ctl, _ = env
    r = c.post("/api/stop", headers={"X-Vicktor-Token": "Ünï-tøken".encode("latin-1")})
    assert r.status_code == 401 and ctl.calls == []
    with c.websocket_connect("/ws?token=%C3%9Cn%C3%AF") as ws:                  # non-ASCII token in the query string
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
        assert e.value.code == 4401


def test_private_files_are_owner_only(tmp_path):
    from backend.security.audit_logger import AuditLog
    log = tmp_path / "audit.log"
    log.write_text("old\n"); log.chmod(0o644)                                     # a log created by an older version
    AuditLog(log).write("action", kind="note")
    assert oct(log.stat().st_mode)[-3:] == "600"
    from backend.voice.speaker_identity import ProfileStore
    from cryptography.fernet import Fernet
    import numpy as np
    from backend.voice.speaker_identity import Profile
    store = ProfileStore(Fernet(Fernet.generate_key()), root=tmp_path / "profiles")
    store.save(Profile("owner", np.ones((3, 4), np.float32)))
    assert oct((tmp_path / "profiles").stat().st_mode)[-3:] == "700"
    assert oct((tmp_path / "profiles" / "owner.vprof").stat().st_mode)[-3:] == "600"
