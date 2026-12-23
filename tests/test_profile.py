import pytest
import torch
from torch import nn

import neuratrace as nt


def test_batches():
    m = nn.Sequential(nn.Linear(2,3), nn.ReLU(), nn.Linear(3,1))
    batch = (torch.ones(4,2), torch.ones(4,1))
    opt = torch.optim.Adam(m.parameters())
    before = [p.clone() for p in m.parameters()]
    state = torch.get_rng_state()
    r = nt.profile(m,[batch]*4,nn.MSELoss(),opt,max_batches=2,dry_run=True,browser=False)
    assert r.status == "ok" and len(r.profiles) == 2
    assert r.profiles[0].rows[-1].update > 0
    assert r.profiles[1].rows[-1].output_bytes == 16
    assert r.profiles[0].rows[-1].grad is not None
    assert all(torch.equal(a,b) and b.grad is None for a,b in zip(before,m.parameters()))
    assert not opt.state and torch.equal(state,torch.get_rng_state())


def test_flags():
    m = nn.Sequential(nn.Linear(2,2), nn.ReLU(), nn.Linear(2,1))
    m[0].requires_grad_(False)
    m[0].weight.data.zero_()
    m[0].bias.data.fill_(-1)
    r = nt.profile(m,[(torch.ones(1,2),torch.zeros(1,1))],nn.MSELoss(),browser=False)
    rows = r.profiles[0].rows
    assert "Silent ReLU sample" in rows[2].notes
    assert "weight frozen" in rows[1].notes
    assert rows[1].update is None


def test_stop():
    m = nn.Linear(2,1)
    batch = (torch.ones(4,2), torch.ones(4,1))
    r = nt.profile(m,[batch,(torch.ones(4,3),batch[1]),batch],nn.MSELoss(),browser=False)
    assert len(r.profiles)==2 and r.status=="error"
    with pytest.raises(ValueError):
        nt.profile(m,[],nn.MSELoss(),browser=False)


def test_compare_cpu():
    torch.manual_seed(3)
    m = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    x, y = torch.randn(8, 4), torch.randn(8, 2)
    loss = nn.MSELoss()
    report = nt.profile(m, [(x, y)], loss, browser=False, high=1e-8, low=0)
    loss(m(x), y).backward()
    for path, module in m.named_modules():
        row = next(r for r in report.profiles[0].rows if r.path == path)
        gradients = [p.grad.flatten() for p in module.parameters(recurse=False)]
        if gradients:
            assert row.grad == pytest.approx(torch.cat(gradients).norm().item(), abs=1e-5)
            assert "Large gradient" in row.notes
    assert sum(report.profiles[0].rows[2].bins) == 32


def test_unused_and_nonfinite():
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.active = nn.Linear(2, 1)
            self.unused = nn.Linear(2, 1)

        def forward(self, x):
            return self.active(x)

    batch = torch.ones(3, 2), torch.ones(3, 1)
    m = Branch()
    r = nt.profile(m, [batch], nn.MSELoss(), browser=False)
    notes = r.profiles[0].rows[-1].notes
    assert "Not called" in notes and "weight missing gradient" in notes
    batch[0][0, 0] = torch.nan
    r = nt.profile(m, [batch], nn.MSELoss(), browser=False)
    assert r.status == "error"
    assert "Nonfinite output" in r.profiles[0].rows[1].notes
