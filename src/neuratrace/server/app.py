import asyncio
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers

from .watcher import Session

DIST = Path(__file__).resolve().parents[1] / "web_dist"


class LocalOnly:
    def __init__(self, app, port):
        self.app = app
        self.hosts = {f"{host}:{port}" for host in ("localhost", "127.0.0.1", "[::1]")}
        self.origins = {"http://" + host for host in self.hosts}

    async def __call__(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            headers = Headers(scope=scope)
            origins = headers.getlist("origin")
            if (
                len(headers.getlist("host")) != 1
                or headers.get("host") not in self.hosts
                or len(origins) > 1
                or any(o not in self.origins for o in origins)
            ):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await PlainTextResponse("Local access only", status_code=403)(
                        scope, receive, send
                    )
                return
        await self.app(scope, receive, send)


def create_app(session: Session | None, port: int) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        worker = asyncio.create_task(session.run()) if session else None
        try:
            yield
        finally:
            if worker:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(LocalOnly, port=port)

    @app.get("/api/state")
    async def state():
        return (
            session.state
            if session
            else {"type": "idle", "status": "idle", "last_good": None}
        )

    @app.websocket("/ws")
    async def socket(ws: WebSocket):
        await ws.accept()
        changed = asyncio.Event()
        if session:
            session.listeners.add(changed)

        async def send_updates():
            while True:
                changed.clear()
                await ws.send_json(await state())
                await changed.wait()

        sender = asyncio.create_task(send_updates())
        try:
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass
        finally:
            if session:
                session.listeners.discard(changed)
            sender.cancel()
            with suppress(asyncio.CancelledError, OSError, RuntimeError):
                await sender

    if (DIST / "index.html").is_file():

        @app.get("/")
        async def viewer():
            html = (DIST / "index.html").read_text(encoding="utf8")
            return HTMLResponse(
                html.replace("<head>", '<head><meta name="neuratrace-live" content="1">'),
                headers={"Cache-Control": "no-store"},
            )

        app.mount("/", StaticFiles(directory=DIST))
    return app
