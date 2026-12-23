"""Local browser delivery of a completed inspection."""

import json
import os
import sys
import tempfile
import webbrowser
from pathlib import Path

from . import notebook
from .schema import Result

TEMPLATE = Path(__file__).parent / "web_dist" / "snapshot.html"


def show(result: Result, name: str, delivery: notebook.Delivery = "auto") -> None:
    """Save a private snapshot and keep the result usable if delivery fails."""
    try:
        target = notebook.detect() if delivery == "auto" else delivery
        template = TEMPLATE.read_text(encoding="utf-8")
        if template.count("__NT_REPORT__") != 1:
            raise ValueError("Invalid viewer template")
        payload = json.dumps(
            {
                "name": name,
                "status": result.status,
                "revision": 1,
                "result": result.model_dump(by_alias=True, mode="json"),
                "editor": "",
                "last_good": None,
            },
            ensure_ascii=True,
        ).replace("<", r"\u003c")
    except (OSError, ValueError) as exc:
        print(
            f"NeuraTrace viewer unavailable ({exc}). For a source checkout, "
            "run pnpm -C web install and pnpm -C web build.",
            file=sys.stderr,
        )
        return

    try:
        html = template.replace("__NT_REPORT__", payload)
        if target == "local" and (
            not sys.platform.startswith("linux")
            or any(os.getenv(key) for key in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER"))
        ):
            try:
                from . import workspace

                path, url, launch = workspace.publish(html)
                result._viewer_path = str(path)
                result._viewer_url = url
                print(f"Open NeuraTrace: {url}", file=sys.stderr)
                if launch:
                    try:
                        opened = webbrowser.open_new_tab(url)
                    except Exception:  # noqa: BLE001 - browser handlers vary
                        opened = False
                    if not opened:
                        workspace.command(path.parent, "release")
                return
            except Exception as exc:  # noqa: BLE001 - preserve offline delivery
                print(
                    f"NeuraTrace workspace unavailable ({exc}), using snapshot.",
                    file=sys.stderr,
                )
        with tempfile.NamedTemporaryFile(
            dir=notebook.directory("local" if target == "snapshot" else target),
            mode="w",
            encoding="utf-8",
            prefix="neuratrace-",
            suffix=".html",
            delete=False,
        ) as output:
            try:
                output.write(html)
                output.flush()
            except OSError:
                output.close()
                Path(output.name).unlink(missing_ok=True)
                raise
        path = Path(output.name).resolve()
        result._viewer_path = str(path)
        if target not in ("local", "snapshot"):
            notebook.deliver(result, target, path)
            return
        url = path.as_uri()
        result._viewer_url = url
    except (OSError, ValueError) as exc:
        print(
            f"NeuraTrace could not save the snapshot ({exc}). "
            "Use a writable working directory or browser=False.",
            file=sys.stderr,
        )
        return

    print(f"Open NeuraTrace: {url}", file=sys.stderr)
    if sys.platform.startswith("linux") and not any(
        os.getenv(key) for key in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER")
    ):
        return
    try:
        webbrowser.open_new_tab(url)
    except Exception:  # noqa: BLE001 - third-party browser handlers can fail
        # The printed link remains available even when a handler raises.
        return
