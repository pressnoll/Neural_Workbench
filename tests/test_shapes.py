import json
from importlib import import_module

import pytest
import torch
from torch import nn

from neuratrace.runner.shapes import parse, trace
from neuratrace.runner.tree import tree
from neuratrace.schema import Result
from scripts.gen_golden import GOOD, OUT, record
from tests.test_inspect import cli, walk


def run(model, kwargs, watch=True):
    result = Result(root=tree(model))
    trace(model, result, kwargs, watch)
    return result


def metadata(root):
    return {
        n.id or "<root>": {
            "inputs": [t.shape for t in n.in_shapes],
            "output": n.out_shapes[0].shape,
            "parameters": n.param_count,
            "input_dtypes": [t.dtype for t in n.in_shapes],
            "output_dtype": n.out_shapes[0].dtype,
        }
        for n in walk(root)
    }


@pytest.mark.parametrize("name", GOOD)
def test_cpu_meta(name):
    fixture = import_module("tests.fixtures.models." + name)
    with torch.device("meta"):
        model = fixture.build()
    result = run(model, {k: v.to("meta") for k, v in fixture.EXAMPLE_INPUT.items()})
    assert result.error is None and not result.warnings
    assert (
        metadata(result.root)
        == record(name)
        == json.loads((OUT / f"{name}.json").read_text())
    )


def test_shared_nested():
    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.ReLU()

        def forward(self, x):
            return {"nested": ([self.layer(x)], self.layer(x.T))}

    m = Twice()
    result = run(m, parse(["x:float32[2,3]"]))
    layer = result.root.children[0]
    assert layer.call_count == 2 and layer.exec_index == 1
    assert [c.out_shapes[0].shape for c in layer.calls] == [[2, 3], [3, 2]]
    assert len(result.root.out_shapes) == 2
    assert not m.layer._forward_hooks and not m._forward_pre_hooks


@pytest.mark.parametrize(
    "bad", ["x:bad[3]", "a-b:int64[2]", "x:float32[-1]", "x:float32[2,]"]
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        parse([bad])


def test_hf_forward(tmp_path):
    t = pytest.importorskip("transformers")
    config = t.GPT2Config(
        n_layer=2,
        n_head=4,
        n_embd=64,
        vocab_size=128,
        architectures=["GPT2LMHeadModel"],
        use_cache=False,
    )
    config.save_pretrained(tmp_path)
    cpu = run(
        t.GPT2LMHeadModel(config),
        {"input_ids": torch.zeros(1, 16, dtype=torch.long)},
        False,
    )
    data = cli("--hf", str(tmp_path), "--input", "input_ids:int64[1,16]")
    meta = Result.model_validate(data)
    assert not meta.error and not cpu.error
    assert [(n.id, n.calls) for n in walk(meta.root)] == [
        (n.id, n.calls) for n in walk(cpu.root)
    ]
    assert meta.root.out_shapes[0].shape == [1, 16, 128]
    (tmp_path / "config.json").write_text('{"model_type":"neuratrace_unsupported"}')
    assert cli("--hf", str(tmp_path), "--forward")["error"]


def test_grainnet():
    result = cli("examples/grain_net.py:build", "--input", "input:float32[1,3,64,64]")
    assert result["root"]["out_shapes"] == [{"shape": [1, 4], "dtype": "float32"}]
    assert result["root"]["children"][2]["out_shapes"][0]["shape"] == [1, 16, 32, 32]


def test_duplicate():
    with pytest.raises(ValueError):
        parse(["x:int64[2]", "x:float32[3]"])
