import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from torch import nn

from neuratrace.runner.source import capture
from neuratrace.schema import Result
from neuratrace.server.app import create_app
from neuratrace.server.watcher import Session

DIR = Path(__file__).parent / "fixtures/models"


@pytest.mark.parametrize(
    "name",
    [
        "mlp",
        "mini_gpt",
        "cnn_skip",
        "bug_shape",
        "bug_dynamic",
        "bug_broadcast",
        "bug_syntax",
    ],
)
def test_protocol(name):
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "neuratrace.runner.main",
            "--file",
            str(DIR / (name + ".py")),
            "--factory",
            "build",
            "--timeout",
            "30",
        ],
        capture_output=True,
        timeout=45,
        check=True,
    )
    result = Result.model_validate_json(r.stdout)
    assert result.status == (
        "error" if name in ("bug_syntax", "bug_shape", "bug_dynamic") else "ok"
    )
    if name in ("mlp", "mini_gpt"):

        def paths(node):
            assert node.source.file.endswith(name + ".py")
            yield node.id, node.source.line
            for child in node.children:
                yield from paths(child)

        lines = dict(paths(result.root))
        checks = (
            {"0": 9, "1": 9, "2": 9, "3": 9, "4": 9}
            if name == "mlp"
            else {
                "embedding": 27,
                "position": 28,
                "blocks": 29,
                "head": 30,
                "blocks.0.ff.0": 15,
            }
        )
        assert checks.items() <= lines.items()


def test_restore():
    original = nn.Module.__init__
    with pytest.raises(RuntimeError), capture("example.py"):
        raise RuntimeError
    assert nn.Module.__init__ is original


def test_local_only():
    with TestClient(create_app(None, 8765), base_url="http://127.0.0.1:8765") as c:
        assert c.get("/api/state").json()["status"] == "idle"
        for headers in [
            {"Host": "example.com"},
            {"Origin": "https://example.com"},
            {"Host": "localhost:1234"},
        ]:
            assert c.get("/api/state", headers=headers).status_code == 403
        with (
            pytest.raises(WebSocketDisconnect),
            c.websocket_connect(
                "ws://localhost:8765/ws", headers={"origin": "https://example.com"}
            ),
        ):
            pytest.fail("Unexpected connection")
        with c.websocket_connect("ws://localhost:8765/ws") as ws:
            assert ws.receive_json()["status"] == "idle"


def test_live(tmp_path):
    f = tmp_path / "net.py"
    dep = tmp_path / "local_layer.py"
    dep.write_text("width=2")
    (tmp_path / "check.txt").write_text("ok")
    source = 'from pathlib import Path\nassert Path("check.txt").read_text()=="ok"\nfrom local_layer import width\nimport torch\nprint("model output")\ndef build():return torch.nn.Linear(2,width)'
    f.write_text(source)
    session = Session(f, "build", ["input:float32[1,2]"], 30)
    with (
        TestClient(create_app(session, 8765), base_url="http://localhost:8765") as c,
        c.websocket_connect("ws://localhost:8765/ws") as ws,
    ):

        def final():
            while True:
                item = ws.receive_json()
                if item["status"] not in ("idle", "running"):
                    return item

        assert final()["last_good"]["root"]["param_count"] == 6
        for width in range(3, 8):
            dep.write_text(f"width={width}")
            time.sleep(0.07)
        result = final()
        assert result["last_good"]["root"]["param_count"] == 21
        assert result["revision"] == 2
        assert session.process is None
        f.write_text("def bad(")
        broken = final()
        assert (
            broken["status"] == "error" and broken["last_good"] == result["last_good"]
        )
        f.write_text(source)
        assert final()["status"] == "ok"
        f.write_text((DIR / "bug_loop.py").read_text())
        assert ws.receive_json()["status"] == "running"
        time.sleep(0.5)
        pid = session.process.pid
        f.write_text(source)
        assert final()["status"] == "ok" and not psutil.pid_exists(pid)
        session.timeout = 4
        f.write_text((DIR / "bug_loop.py").read_text())
        assert final()["status"] == "timeout"
        assert session.process is None
