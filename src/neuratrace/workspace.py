"""One loopback viewer per working directory. Reports only travel over disk and WS."""

import asyncio
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from filelock import FileLock

HOST = "127.0.0.1"
DIST = Path(__file__).resolve().parent / "web_dist"


def directory() -> Path:
    root = Path(
        os.environ.get(
            "NEURATRACE_WORKSPACE_DIR", Path.home() / ".cache" / "neuratrace"
        )
    )
    key = hashlib.sha256(
        os.fsencode(os.path.normcase(str(Path.cwd().resolve())))
    ).hexdigest()
    return root.resolve() / key


def save(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text.encode())
            f.close()
            tmp.replace(path)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def command(folder: Path, action: str) -> tuple[str, bool] | None:
    try:
        port, writer, viewer = json.loads((folder / "service.json").read_text())
        conn = HTTPConnection(HOST, port, timeout=2)
        try:
            conn.request("POST", f"/{writer}/{action}", body=b"")
            response = conn.getresponse()
            if response.status == 200 and response.getheader("X-Viewer") == viewer:
                return f"http://{HOST}:{port}/{viewer}/", response.read() == b"open"
        finally:
            conn.close()
    except (OSError, HTTPException, ValueError, TypeError):
        pass
    return None


def publish(html: str) -> tuple[Path, str, bool]:
    folder = directory()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "latest.html"
    with FileLock(str(folder / "lock"), timeout=12):
        save(path, html)
        response = command(folder, "sync")
        if not response:
            (folder / "service.json").unlink(missing_ok=True)
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                [
                    str(DIST.parent.parent),
                    *[
                        str(Path(p).resolve())
                        for p in env.get("PYTHONPATH", "").split(os.pathsep)
                        if p
                    ],
                ]
            )
            child = subprocess.Popen(
                [sys.executable, "-m", "neuratrace.workspace"],
                cwd=folder,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=os.name != "nt",
                creationflags=0x208
                if os.name == "nt"
                else 0,  # detached, new process group
            )
            deadline = time.monotonic() + 8
            while child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
                response = command(folder, "sync")
                if response:
                    break
            if not response:
                if child.poll() is None:
                    child.terminate()
                raise OSError("local viewer did not start")
        return path, response[0], response[1]


def serve(folder: Path) -> None:
    import uvicorn
    from fastapi import FastAPI, Request, Response, WebSocket
    from fastapi.staticfiles import StaticFiles

    sock = socket.socket()
    sock.bind((HOST, 0))
    port = sock.getsockname()[1]
    host = f"{HOST}:{port}"
    writer, viewer = secrets.token_urlsafe(), secrets.token_urlsafe()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/assets", StaticFiles(directory=DIST / "assets"))
    index = (
        (DIST / "index.html")
        .read_text(encoding="utf8")
        .replace(
            "<head>",
            '<head><meta name="neuratrace-live"><meta name="neuratrace-workspace">',
        )
    )
    clients: set[WebSocket] = set()
    latest = ""
    revision = 0
    pending = 0.0
    last = time.monotonic()

    @app.get(f"/{viewer}/")
    async def page(request: Request) -> Response:
        if request.headers.get("host") != host:
            return Response(status_code=403)
        return Response(
            index,
            media_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "frame-ancestors 'none'",
            },
        )

    @app.websocket(f"/{viewer}/ws")
    async def stream(ws: WebSocket) -> None:
        nonlocal pending, last
        if (
            ws.headers.get("host") != host
            or ws.headers.get("origin") != "http://" + host
        ):
            await ws.close()
            return
        await ws.accept()
        clients.add(ws)
        pending = 0
        try:
            if latest:
                await ws.send_text(latest)
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass
        finally:
            clients.discard(ws)
            last = time.monotonic()

    @app.post(f"/{writer}/{{action}}")
    async def update(action: str, request: Request) -> Response:
        nonlocal latest, revision, last, pending
        if (
            request.headers.get("host") != host
            or "origin" in request.headers
            or server.should_exit
        ):
            return Response(status_code=403)
        launch = False
        if action == "sync":
            html = (folder / "latest.html").read_text(encoding="utf8")
            report = json.loads(
                html.split('<script id="nt-report" type="application/json">', 1)[
                    1
                ].split("</script>", 1)[0]
            )
            revision += 1
            report["revision"] = revision
            latest = json.dumps(report)
            last = time.monotonic()
            for client in tuple(clients):
                try:
                    await asyncio.wait_for(client.send_text(latest), 1)
                except Exception:  # noqa: BLE001 - isolate disconnected viewers
                    clients.discard(client)
            launch = not clients and last >= pending
            if launch:
                pending = last + 8
        elif action == "release":
            pending = 0
        elif action == "stop":
            server.should_exit = True
        return Response("open" if launch else "reuse", headers={"X-Viewer": viewer})

    server = uvicorn.Server(
        uvicorn.Config(app, access_log=False, proxy_headers=False, log_level="error")
    )

    async def run() -> None:
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not task.done() and not server.started:
            await asyncio.sleep(0.01)
        if server.started:
            save(folder / "service.json", json.dumps([port, writer, viewer]))
        while not task.done():
            await asyncio.sleep(1)
            if not clients and time.monotonic() - last > 300:
                server.should_exit = True
        await task

    asyncio.run(run())


if __name__ == "__main__":
    serve(Path.cwd())
