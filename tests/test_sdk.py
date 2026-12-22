import random

import numpy as np
import pytest
import torch
from torch import nn

import neuratrace as nt
from examples.grain_net import build
from neuratrace.schema import Result


@pytest.fixture(autouse=True)
def without_browser(monkeypatch):
    monkeypatch.setenv("NEURATRACE_OPEN_BROWSER", "0")


def test_structure():
    model = build()
    result = nt.inspect(model)
    assert result.status == "ok"
    assert result.root.param_count == 5220
    assert len(result.root.children) == 8
    assert result.root.call_count == 0
    assert Result.model_validate_json(result.model_dump_json(by_alias=True)) == result


def test_grain_forward():
    result = nt.inspect(build(), torch.zeros(2, 3, 64, 64))
    assert result.status == "ok", result.error
    assert result.root.out_shapes[0].shape == [2, 4]
    assert result.root.children[-1].in_shapes[0].shape == [2, 32]


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(2, 2)

    def forward(self, x, y):
        return self.shared(x) + self.shared(y)


@pytest.mark.parametrize("style", ["named", "mixed", "positional"])
def test_arguments(style):
    x = torch.ones(1, 2)
    model = Pair()
    if style == "named":
        result = nt.inspect(model, {"x": x, "y": x})
    elif style == "mixed":
        result = nt.inspect(model, x, kwargs={"y": x})
    else:
        result = nt.inspect(model, (x, x))
    assert result.status == "ok"
    assert result.root.param_count == 6
    assert result.root.children[0].call_count == 2


@pytest.mark.parametrize("fail", [True, False])
def test_isolation(fail):
    class Mutator(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(2, 2)
            self.register_buffer("counter", torch.zeros(1))

        def forward(self, x):
            self.counter.add_(1)
            self.layer.weight.zero_()
            random.random()
            np.random.rand()
            x.add_(torch.rand_like(x))
            return self.layer(x)

    model = Mutator()
    model.layer.eval()
    model.layer.weight.grad = torch.ones_like(model.layer.weight)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.zeros(1, 3 if fail else 2)
    rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    result = nt.inspect(model, x)
    assert result.status == ("error" if fail else "ok")
    if fail:
        assert result.error.module_path == "layer"
        assert not result.root.children[0].calls[0].completed
    assert model.training and not model.layer.training
    assert not model.layer._forward_hooks and not model.layer._forward_pre_hooks
    assert all(torch.equal(initial[k], v) for k, v in model.state_dict().items())
    assert model.layer.weight.grad.eq(1).all() and x.eq(0).all()
    assert torch.equal(rng[0], torch.get_rng_state())
    assert rng[1] == random.getstate()
    np.testing.assert_equal(rng[2], np.random.get_state())


def test_unsafe_copy():
    class Unsafe(nn.Identity):
        def __deepcopy__(self, memo):
            return self

    model = Unsafe()
    result = nt.inspect(model, torch.ones(1))
    assert result.status == "error" and result.root.call_count == 0
    assert model.training


def test_invalid():
    with pytest.raises(TypeError):
        nt.inspect("model.py")


def test_existing_runner_signature():
    from neuratrace.runner.shapes import trace
    from neuratrace.runner.tree import tree

    with torch.device("meta"):
        model = build()
        result = Result(root=tree(model))
        trace(model, result, {"input": torch.empty(1, 3, 64, 64)}, False, {})
    assert result.status == "ok"
    assert result.root.out_shapes[0].shape == [1, 4]


def test_public_api():
    assert nt.inspect.__module__ == "neuratrace.sdk"
    assert Result.__module__ == "neuratrace.schema"
