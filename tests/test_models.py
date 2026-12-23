import json
import subprocess
import sys

import pytest
import torch

from scripts.gen_golden import GOOD, OUT, record
from tests.fixtures.models import bug_broadcast, bug_dynamic, bug_shape


@pytest.mark.parametrize("name", GOOD)
def test_cpu(name):
    data = record(name)
    assert data == json.loads((OUT / (name + ".json")).read_text())
    assert data["<root>"]["parameters"] < 1000000


def test_shape():
    with pytest.raises(RuntimeError, match="mat1 and mat2"):
        bug_shape.build()(**bug_shape.EXAMPLE_INPUT)


def test_broadcast():
    assert bug_broadcast.build()(**bug_broadcast.EXAMPLE_INPUT).shape == (4, 4)


def test_dynamic():
    with pytest.raises((NotImplementedError, RuntimeError)):
        bug_dynamic.build()(torch.ones(4, device="meta"))


def test_syntax():
    with pytest.raises(SyntaxError):
        __import__("tests.fixtures.models.bug_syntax")


def test_loop():
    code = "from tests.fixtures.models.bug_loop import build;print('ready',flush=True);build()"
    with pytest.raises(subprocess.TimeoutExpired) as exc:
        subprocess.run(
            [sys.executable, "-c", code], check=False, timeout=10, capture_output=True
        )
    assert exc.value.stdout in (b"ready\n", b"ready\r\n")
