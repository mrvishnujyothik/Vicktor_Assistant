"""Local control + monitoring API for the dashboard.

Security: binds to 127.0.0.1 only; every API call and the WebSocket need a random per-run token
(printed in the URL when you start the assistant) and a same-origin check, so a web page you happen
to visit cannot drive your Mac through localhost."""
from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
from pathlib import Path
from typing import Optional, Protocol
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .events import EventBus

DIST = Path(__file__).resolve().parents[2] / "apps" / "dashboard" / "dist"


class Controller(Protocol):
    def ui_set_persona(self, key: str) -> None: ...
    def ui_stop(self) -> None: ...
    def ui_mute(self, muted: bool) -> None: ...
    def ui_confirm(self, ok: bool) -> None: ...
    def ui_text(self, text: str) -> None: ...
    def ui_set_barge_in(self, on: bool) -> None: ...


class TalkoverBody(BaseModel):
    on: bool


class AudioSelectBody(BaseModel):
    mode: str
    input: Optional[str] = None
    output: Optional[str] = None


class AudioTestBody(BaseModel):
    kind: str = Field(pattern="^(input|output)$")
    device: Optional[str] = None


class PersonaBody(BaseModel):
    key: str


class MuteBody(BaseModel):
    muted: bool


class ConfirmBody(BaseModel):
    ok: bool


class TextBody(BaseModel):
    text: str


def _token_ok(given: Optional[str], expected: str) -> bool:
    """Constant-time compare that cannot crash on non-ASCII input (compare_digest raises TypeError on it)."""
    if not given:
        return False
    return secrets.compare_digest(given.encode("utf-8", "surrogatepass"), expected.encode("utf-8"))


def _origin_ok(origin: Optional[str], host: Optional[str]) -> bool:
    if not origin:                       # non-browser clients (curl, tests) send no Origin
        return True
    o = urlparse(origin)
    return o.hostname in ("127.0.0.1", "localhost") and (host or "").split(":")[0] in ("127.0.0.1", "localhost")


def create_app(bus: EventBus, controller: Controller, token: str, dist: Path = DIST, version: str = "dev",
               memory=None, metrics=None, audio=None, daie=None, daie_stop=None) -> FastAPI:
    started = time.time()
    app = FastAPI(title="Vicktor console", docs_url=None, redoc_url=None, openapi_url=None)

    def auth(x_vicktor_token: Optional[str] = Header(None), origin: Optional[str] = Header(None),
             host: Optional[str] = Header(None)) -> None:
        if not _token_ok(x_vicktor_token, token):
            raise HTTPException(401, "bad token")
        if not _origin_ok(origin, host):
            raise HTTPException(403, "bad origin")

    @app.get("/api/health")
    def health():
        """No token needed: lets the page tell 'server is down' apart from 'my token is stale'."""
        return {"ok": True, "version": version, "started": started}

    @app.get("/api/metrics", dependencies=[Depends(auth)])
    def get_metrics():
        """Measured latency per stage (p50/p95/p99) against the 1.5 s first-audio target. Empty until real samples exist."""
        return metrics.summary() if metrics is not None else {"stages": {}, "target_first_audio": 1.5, "within_target": None, "errors": [], "recoveries": []}

    @app.get("/api/daie", dependencies=[Depends(auth)])
    def get_daie():
        """Real self-improvement state only: settings, gates, jobs, backlog, waiting upgrade, history. Nothing is invented."""
        return daie() if daie is not None else {"enabled": False}

    @app.post("/api/daie/stop", dependencies=[Depends(auth)])
    def daie_stop_route():
        """Stops all self-improvement. There is deliberately no resume route: that needs a person at the keyboard."""
        if daie_stop is None:
            raise HTTPException(404, "not available")
        return {"ok": True, "message": daie_stop()}

    @app.get("/api/audio", dependencies=[Depends(auth)])
    def get_audio():
        if audio is None:
            raise HTTPException(404, "audio manager not attached")
        return audio.status()

    @app.post("/api/audio/select", dependencies=[Depends(auth)])
    def select_audio(b: AudioSelectBody):
        if audio is None:
            raise HTTPException(404, "audio manager not attached")
        names = {d.name for d in audio.list_devices()}
        for n in (b.input, b.output):
            if n and n != "auto" and n not in names:
                raise HTTPException(422, "unknown device")          # only real, currently listed devices can be chosen
        try:
            audio.set_selection(b.mode, b.input, b.output)
        except ValueError as e:
            raise HTTPException(422, str(e))
        bus.emit("audio", value=audio.status())
        return audio.status()

    @app.post("/api/audio/test", dependencies=[Depends(auth)])
    def test_audio(b: AudioTestBody):
        """Real capture / real playback on the chosen device, one at a time. Muted mic is respected: no capture while muted."""
        if audio is None:
            raise HTTPException(404, "audio manager not attached")
        devs = {d.name: d for d in audio.list_devices()}
        dev = devs.get(b.device) if b.device else None
        if b.device and dev is None:
            raise HTTPException(422, "unknown device")
        if b.kind == "input":
            if getattr(controller, "mic_muted", False):
                return {"ok": False, "device": b.device, "error": "microphone is muted"}
            res = audio.test_input(dev)
        else:
            res = audio.test_output(dev)
        audio.emit("test_" + b.kind, ok=res.get("ok"), name=res.get("device"), level=res.get("level_dbfs"), error=res.get("error"))
        return res

    @app.get("/api/memory", dependencies=[Depends(auth)])
    def get_memory():
        return {"count": memory.count() if memory else 0, "items": memory.all(50) if memory else []}

    @app.delete("/api/memory/{mem_id}", dependencies=[Depends(auth)])
    def delete_memory(mem_id: int):
        if memory is None or not memory.delete(mem_id):
            raise HTTPException(404, "no such memory")
        bus.emit("memory", value={"count": memory.count()})
        return {"ok": True}

    @app.get("/api/snapshot", dependencies=[Depends(auth)])
    def snapshot():
        return bus.snapshot()

    @app.post("/api/persona", dependencies=[Depends(auth)])
    def persona(b: PersonaBody):
        if b.key not in ("vicktor", "doom"):
            raise HTTPException(422, "unknown persona")
        controller.ui_set_persona(b.key)
        return {"ok": True}

    @app.post("/api/stop", dependencies=[Depends(auth)])
    def stop():
        controller.ui_stop()
        return {"ok": True}

    @app.post("/api/talkover", dependencies=[Depends(auth)])
    def talkover(b: TalkoverBody):
        """Whether speaking over a reply interrupts it."""
        if not hasattr(controller, "ui_set_barge_in"):
            raise HTTPException(404, "not available")
        controller.ui_set_barge_in(b.on)
        return {"ok": True, "on": b.on}

    @app.post("/api/mute", dependencies=[Depends(auth)])
    def mute(b: MuteBody):
        controller.ui_mute(b.muted)
        return {"ok": True}

    @app.post("/api/confirm", dependencies=[Depends(auth)])
    def confirm(b: ConfirmBody):
        controller.ui_confirm(b.ok)
        return {"ok": True}

    @app.post("/api/say", dependencies=[Depends(auth)])
    def say(b: TextBody):
        text = b.text.strip()
        if not text or len(text) > 600:
            raise HTTPException(422, "text must be 1-600 characters")
        controller.ui_text(text)
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(sock: WebSocket, token_q: Optional[str] = Query(None, alias="token")):
        await sock.accept()                  # accept first, so the page receives a real close code (not a bare 403)
        if not _token_ok(token_q, token):
            await sock.close(code=4401, reason="bad token")
            return
        if not _origin_ok(sock.headers.get("origin"), sock.headers.get("host")):
            await sock.close(code=4403, reason="bad origin")
            return
        loop = asyncio.get_running_loop()
        q: "asyncio.Queue[dict]" = asyncio.Queue(maxsize=500)

        def push(ev: dict) -> None:       # called from assistant threads
            def put():
                try:
                    q.put_nowait(ev)
                except asyncio.QueueFull:
                    pass
            loop.call_soon_threadsafe(put)

        unsub = bus.subscribe(push)
        try:
            await sock.send_text(json.dumps({"type": "snapshot", **bus.snapshot()}))
            while True:
                ev = await q.get()
                await sock.send_text(json.dumps(ev))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            unsub()

    if dist.exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets") if (dist / "assets").exists() else None

        @app.get("/")
        def index():
            return FileResponse(dist / "index.html")
    else:
        @app.get("/")
        def missing():
            return {"error": "UI not built. Run scripts/build_ui.sh"}
    return app


def start_system_monitor(bus: EventBus, interval: float = 2.0) -> threading.Thread:
    import psutil

    def loop():
        psutil.cpu_percent(None)
        while True:
            time.sleep(interval)
            bus.emit("system", cpu=psutil.cpu_percent(None), mem=psutil.virtual_memory().percent)
    t = threading.Thread(target=loop, daemon=True, name="sysmon")
    t.start()
    return t


def serve(app: FastAPI, port: int = 8765) -> threading.Thread:
    import uvicorn
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", ws_ping_interval=20)
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True, name="ui-server")
    t.start()
    return t
