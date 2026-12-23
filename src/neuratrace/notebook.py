"""Notebook delivery. Never expose a kernel filesystem or require public tunnels."""

import html
import os
import re
import secrets
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import import_module
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import Literal

from .schema import Result

Delivery = Literal["auto", "local", "snapshot", "jupyter", "kaggle", "colab"]
KAGGLE = Path("/kaggle/working")


def detect() -> Delivery:
    if os.getenv("KAGGLE_KERNEL_RUN_TYPE") or os.getenv("KAGGLE_URL_BASE"):
        return "kaggle"
    get_shell = getattr(sys.modules.get("IPython"), "get_ipython", None)
    shell = get_shell() if callable(get_shell) else None
    if type(shell).__module__.startswith("google.colab.") or os.getenv(
        "COLAB_RELEASE_TAG"
    ):
        return "colab"
    if getattr(shell, "kernel", None) is not None or os.getenv(
        "JUPYTERHUB_SERVICE_PREFIX"
    ):
        return "jupyter"
    return "local"


def directory(target: Delivery) -> Path | None:
    if target == "local":
        return None
    if target == "kaggle" and KAGGLE.is_dir():
        return KAGGLE
    return Path.cwd()


def proxy_base() -> str | None:
    # The server may be installed in a different environment from the kernel.
    # Only use a proxy explicitly configured by the operator.
    base = os.getenv("NEURATRACE_JUPYTER_BASE", "")
    if not re.fullmatch(r"/(?:[A-Za-z0-9_@.~-]+/)*", base):
        return None
    if any(part in (".", "..") for part in base.split("/")):
        return None
    return base


def open_proxy(data: bytes, base: str, ttl: float = 300) -> str:
    """Serve one immutable document to the notebook's authenticated reverse proxy."""
    route = "/" + secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path != route or monotonic() >= expires:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "sandbox allow-scripts; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    expires = monotonic() + ttl

    def serve():
        with server:
            while (remaining := expires - monotonic()) > 0:
                server.timeout = min(1.0, remaining)
                server.handle_request()

    url = f"{base}proxy/{server.server_port}{route}"
    try:
        Thread(target=serve, daemon=True, name="neuratrace-snapshot").start()
    except RuntimeError:
        server.server_close()
        raise
    return url


def deliver(result: Result, target: Delivery, path: Path) -> None:
    """Always retain the file even if the notebook's rich output fails."""
    if target == "colab":
        try:
            import_module("google.colab.files").download(str(path))
            print(f"NeuraTrace download requested. Backup in Files: {path}")
            return
        except Exception:  # noqa: BLE001 - optional frontend
            print(f"Download {path} from Colab Files and open it in a browser.")
            return

    base = proxy_base() if target == "jupyter" else None
    if base:
        try:
            result._viewer_url = open_proxy(path.read_bytes(), base)
        except (OSError, RuntimeError):
            print("NeuraTrace proxy unavailable. Use the saved snapshot.")
    print(f"NeuraTrace snapshot: {path}")
    if target == "kaggle":
        print("Download from Files. Remove the HTML before sharing notebook outputs.")
    try:
        display = import_module("IPython.display")
        if result.viewer_url:
            url = html.escape(result.viewer_url, quote=True)
            display.display(
                display.HTML(
                    f'<a href="{url}" target="_blank" rel="noopener noreferrer">Open NeuraTrace</a> (5 min)'
                )
            )
        if path.parent == Path.cwd():
            display.display(
                display.FileLink(path.name, result_html_prefix="Download HTML: ")
            )
    except Exception:  # noqa: BLE001 - frontend may not support rich display
        print("Download the snapshot using the notebook file browser.")
