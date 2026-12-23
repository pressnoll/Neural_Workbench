"""Exercise an installed distribution outside the checkout with no Node on PATH."""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]


def main():
    executable = Path(sys.executable).parent
    env = {**os.environ, "PATH": str(executable), "OMP_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    assert not shutil.which("node", path=env["PATH"])
    cmd = shutil.which("neuratrace", path=env["PATH"])
    assert cmd, "Install the wheel in a clean environment first"
    with tempfile.TemporaryDirectory() as tmp:

        def run(*args):
            return subprocess.check_output(
                args, cwd=tmp, env=env, text=True, timeout=90
            )

        v = version("neuratrace")
        assert run(cmd, "--version").strip() == f"neuratrace {v}"
        print(
            "Python", sys.version.split()[0], "NeuraTrace", v, "Node absent", flush=True
        )
        example = shutil.copy(ROOT / "examples/mlp.py", tmp)
        result = json.loads(run(cmd, "inspect", "mlp.py:build", "--forward", "--json"))
        assert result["root"]["out_shapes"][0]["shape"] == [2, 4]
        run(
            sys.executable,
            "-c",
            """
import torch
import neuratrace as nt
from pathlib import Path
from mlp import build
m = build()
r = nt.validate(m, torch.ones(2,10), torch.tensor([1,2]), torch.nn.CrossEntropyLoss(),
                torch.optim.SGD(m.parameters(), lr=0.01), dry_run=True, delivery='jupyter', browser=True)
assert r.status == "ok" and r.checks[-1].status == 'pass', r.error
assert 'nt-report' in Path(r.viewer_path).read_text(encoding="utf8")
""",
        )
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = subprocess.Popen(
            [cmd, "serve", example + ":build", "--port", str(port)], cwd=tmp, env=env
        )
        opener = build_opener(ProxyHandler({}))

        def fetch(path):
            with opener.open(f"http://127.0.0.1:{port}" + path, timeout=5) as response:
                return response.read()

        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Server exited before inspection")
                try:
                    state = json.loads(fetch("/api/state"))
                except URLError:
                    time.sleep(0.25)
                    continue
                if state["status"] in ("error", "timeout"):
                    raise RuntimeError(state["result"]["error"]["type"])
                if state["status"] == "ok":
                    assert state["result"]["root"]["out_shapes"][0]["shape"] == [2, 4]
                    assert b"neuratrace-live" in fetch("/")
                    print("PASS: CLI, SDK, snapshot, live UI and /api/state")
                    return
                time.sleep(0.25)
            raise TimeoutError("No live inspection within 90 seconds")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
