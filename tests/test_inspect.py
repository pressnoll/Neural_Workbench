import json
import os
import subprocess
import sys
from importlib import import_module

import pytest
import torch
from torch import nn

from neuratrace.runner.rolling import roll
from neuratrace.runner.tree import tree
from scripts.gen_golden import GOOD, OUT


def walk(n):
    yield n
    for child in n.children:
        yield from walk(child)


@pytest.mark.parametrize("name", GOOD)
def test_tree(name):
    fixture = import_module("tests.fixtures.models." + name)
    with torch.device("meta"):
        root = tree(fixture.build())
    roll(root)
    assert {n.id or "<root>": n.param_count for n in walk(root)} == {
        k: v["parameters"]
        for k, v in json.loads((OUT / f"{name}.json").read_text()).items()
    }
    if name == "mini_gpt":
        blocks = next(n for n in walk(root) if n.id == "blocks")
        assert blocks.groups[0].count == len(blocks.children) == 4


def test_nested():
    def block():
        return nn.ModuleList([nn.Linear(2, 2) for _ in range(3)] + [nn.Linear(2, 3)])

    root = tree(nn.Sequential(block(), block()))
    roll(root)
    assert root.groups[0].count == 2
    assert root.children[0].groups[0].count == 3


def test_tied():
    m = nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 10, bias=False))
    m[1].weight = m[0].weight
    assert tree(m).param_count == 40


def cli(*args):
    r = subprocess.run(
        [sys.executable, "-m", "neuratrace.cli", "inspect", *args, "--json"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    data = json.loads(r.stdout)
    assert (r.returncode == 0) == (data["status"] == "ok")
    return data


def test_factory(tmp_path):
    p = tmp_path / "example.py"
    p.write_text(
        'import torch\ndef build():\n print("test")\n m=torch.nn.Linear(2,3)\n assert m.weight.is_meta\n return m\n'
    )
    assert cli(str(p) + ":build")["root"]["param_count"] == 9
    assert cli(str(p) + ":absent")["error"]["file"]
    p.write_text('import torch\ndef build():\n torch.load("missing.pt")\n')
    err = cli(str(p) + ":build")["error"]
    assert err["line"] == 3 and "checkpoint" in err["hint"]
    p.unlink()
    assert cli(str(p) + ":build")["status"] == "error"


def test_dynamic():
    result = cli("tests/fixtures/models/bug_dynamic.py:build")
    assert result["warnings"] and result["root"]["class"] == "Dynamic"


def test_timeout():
    assert (
        cli("tests/fixtures/models/bug_loop.py:build", "--timeout", "1")["error"][
            "type"
        ]
        == "TimeoutExpired"
    )


def test_hf(tmp_path):
    t = pytest.importorskip("transformers")
    config = t.GPT2Config(
        n_layer=2,
        n_head=4,
        n_embd=64,
        vocab_size=128,
        architectures=["GPT2LMHeadModel"],
    )
    config.save_pretrained(tmp_path)
    count = sum(p.numel() for p in t.GPT2LMHeadModel(config).parameters())
    assert cli("--hf", str(tmp_path))["root"]["param_count"] == count


@pytest.mark.network
@pytest.mark.skipif(not os.getenv("NEURATRACE_NETWORK"), reason="opt-in Hub access")
def test_online():
    print(cli("--hf", "gpt2")["root"]["param_count"])


def test_grain_net():
    from examples.grain_net import build

    model = build()
    count = sum(p.numel() for p in model.parameters())
    assert count == 5220 and model(torch.zeros(1, 3, 64, 64)).shape == (1, 4)
    assert cli("examples/grain_net.py:build")["root"]["param_count"] == count
