from copy import deepcopy

import pytest
import torch
from torch import nn

import neuratrace as nt
from neuratrace.schema import Result


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setenv("NEURATRACE_OPEN_BROWSER", "0")


def states(result, stage):
    return [c.status for c in result.checks if c.stage == stage]


def test_step_isolation():
    m = nn.Sequential(
        nn.Linear(3, 5), nn.BatchNorm1d(5), nn.Dropout(0.1), nn.Linear(5, 2)
    )
    x = torch.randn(12, 3)
    y = torch.arange(12) % 2
    opt = torch.optim.Adam(m.parameters())
    loss = nn.CrossEntropyLoss()
    loss(m(x), y).backward()
    opt.step()
    m.eval()
    m[0].train()
    before = deepcopy(m.state_dict()), deepcopy(opt.state_dict())
    grads = [p.grad.clone() for p in m.parameters()]
    rng = torch.get_rng_state()
    with torch.no_grad():
        report = nt.validate(m, x, y, loss, opt, dry_run=True)
    assert report.status == "ok", report.error
    assert states(report, "Step") == ["pass"]
    assert len(report.root.calls) == 1
    torch.testing.assert_close(before[0], m.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(before[1], opt.state_dict(), rtol=0, atol=0)
    assert all(torch.equal(g, p.grad) for g, p in zip(grads, m.parameters()))
    assert torch.equal(rng, torch.get_rng_state()) and not m.training and m[0].training
    assert Result.model_validate_json(report.model_dump_json(by_alias=True)) == report


def test_forward_failure():
    m = nn.Sequential(nn.Linear(2, 3), nn.Linear(5, 2))
    r = nt.validate(m, torch.ones(4, 2), torch.ones(4, 2), nn.MSELoss())
    assert r.error.module_path == "1"
    assert states(r, "Forward") == ["error"]
    assert states(r, "Loss") == states(r, "Gradients") == ["skipped"]


@pytest.mark.parametrize(
    "loss_fn,y",
    [
        (nn.CrossEntropyLoss(), torch.tensor([1, 2])),
        (nn.CrossEntropyLoss(), torch.ones(2)),
        (nn.MSELoss(), torch.ones(2, 1)),
        (nn.MSELoss(reduction="none"), torch.ones(2, 2)),
        (lambda z, y: z.sum() * torch.nan, None),
    ],
)
def test_bad_loss(loss_fn, y):
    r = nt.validate(nn.Linear(2, 2), torch.ones(2, 2), y, loss_fn)
    assert states(r, "Loss") == ["error"] and r.status == "error"
    assert states(r, "Gradients") == ["skipped"]


def test_optimizer_missing_and_foreign():
    m = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    other = nn.Linear(2, 1)
    opt = torch.optim.SGD([*m[0].parameters(), *other.parameters()], lr=0.1)
    r = nt.validate(
        m, torch.ones(3, 2), torch.zeros(3, 1), nn.MSELoss(), opt, dry_run=True
    )
    assert states(r, "Optimizer").count("error") == 3
    assert any(c.module_path == "1" for c in r.checks)
    assert states(r, "Step") == ["skipped"]


def test_unused_frozen_and_zero():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.unused = nn.Linear(2, 1)
            self.unused.bias.requires_grad_(False)
            self.head = nn.Linear(2, 1)

        def forward(self, x):
            return self.head(x) * 0

    m = Net()
    r = nt.validate(m, {"x": torch.ones(3, 2)}, torch.zeros(3, 1), nn.MSELoss())
    assert r.status == "ok"
    assert states(r, "Gradients") == ["warning"] * 3
    assert states(r, "Step") == states(r, "Optimizer") == ["skipped"]


@pytest.mark.parametrize(
    "fn", [lambda z, y: z.detach().sum(), lambda z, y: torch.sqrt(z - z.detach()).sum()]
)
def test_gradient_failures(fn):
    r = nt.validate(nn.Linear(3, 1), torch.ones(2, 3), None, fn)
    assert r.status == "error" and "error" in states(r, "Gradients")


def test_step_failure_and_opt_in():
    class Broken(torch.optim.SGD):
        def step(self, closure=None):
            raise RuntimeError("step failed")

    m = nn.Linear(2, 1)
    args = (
        m,
        torch.ones(2, 2),
        torch.zeros(2, 1),
        nn.MSELoss(),
        Broken(m.parameters(), lr=0.1),
    )
    assert states(nt.validate(*args), "Step") == ["skipped"]
    assert states(nt.validate(*args, dry_run=True), "Step") == ["error"]
    with pytest.raises(ValueError):
        nt.validate(*args[:-1], dry_run=True)


def test_nonfinite_forward():
    m = nn.Linear(2, 1)
    r = nt.validate(m, torch.full((2, 2), float("nan")), None, lambda z, y: z.sum())
    assert states(r, "Forward") == ["error"]
    assert nt.inspect(m).checks == []


def test_replaced_head_explains_binding_without_assuming_history():
    model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 5))
    optimizer = torch.optim.AdamW(model.parameters())
    model[1] = nn.Linear(4, 2)
    batch = (model, torch.ones(2, 3), torch.tensor([0, 1]), nn.CrossEntropyLoss())
    report = nt.validate(*batch, optimizer, dry_run=True, browser=False)
    messages = [c.message for c in report.checks if c.stage == "Optimizer"]
    assert "can happen when a layer is replaced" in messages[0]
    assert "cannot update it" in messages[1]
    assert report.error.module_path is None
    fixed = nt.validate(*batch, torch.optim.AdamW(model.parameters()), browser=False)
    assert fixed.status == "ok"
