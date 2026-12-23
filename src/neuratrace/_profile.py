"""Opt-in measurements on an isolated training run."""
import math
import os
import random
from collections.abc import Mapping
from copy import deepcopy
from itertools import islice
from time import perf_counter

import numpy as np
import torch

from .runner.rolling import roll
from .runner.tree import tree
from .schema import BatchProfile, Measurement, Result
from .validation import check_batch, finish


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list, Mapping)):
        for item in value.values() if isinstance(value, Mapping) else value:
            yield from tensors(item)


def norm(values):
    return math.hypot(*(float(torch.linalg.vector_norm(v.detach().to(
        torch.complex64 if v.is_complex() else torch.float32
    ))) for v in values))


class Monitor:
    def __init__(self, model, low, high):
        self.batch = BatchProfile()
        self.handles = []
        self.rows = {}
        self.low, self.high = low, high
        self.before = {}
        self.model = model

    def attach(self):
        for name, module in self.model.named_modules():
            row = Measurement(path=name, kind=type(module).__name__)
            self.rows[name] = row
            self.batch.rows.append(row)
            self.watch(module, row)

    def watch(self, module, row):
        starts = []
        samples = []
        leaf = not any(module.children())

        def start(m, args):
            row.calls += 1
            starts.append(perf_counter())

        def end(m, args, output):
            row.ms += (perf_counter() - starts.pop()) * 1000
            with torch.no_grad():
                for t in tensors(output):
                    row.output_bytes += t.numel() * t.element_size()
                    if not leaf or not t.numel():
                        continue
                    if t.layout != torch.strided or t.is_quantized or t.is_complex():
                        if "Unsupported activation format" not in row.notes:
                            row.notes.append("Unsupported activation format")
                        continue
                    if not torch.isfinite(t).all() and "Nonfinite output" not in row.notes:
                        row.notes.append("Nonfinite output")
                    # Keep only small scalar summaries, never the activation tensor.
                    flat = t.detach().reshape(-1)
                    part = flat[::max(1, math.ceil(flat.numel() / 4096))].to("cpu", torch.float64)
                    if torch.isfinite(part).all():
                        counts = torch.bincount(torch.bucketize(
                            part.contiguous(), part.new_tensor([-3, -1, -0.1, 0, 0.1, 1, 3])
                        ), minlength=8).tolist()
                        row.bins = [a + b for a,b in zip(row.bins or [0]*8, counts)]
                        samples.append((part.numel(), float(part.mean()), float(part.var(unbiased=False)), int((part == 0).sum())))
            if samples:
                n = sum(s[0] for s in samples)
                mean = sum(k * x for k, x, _, _ in samples) / n
                variance = sum(k * (v + (x - mean)**2) for k, x, v, _ in samples) / n
                if math.isfinite(mean) and math.isfinite(variance):
                    row.mean, row.std = mean, math.sqrt(variance)
                    row.zeros = sum(s[3] for s in samples) / n

        self.handles.extend([module.register_forward_pre_hook(start), module.register_forward_hook(end)])

    def before_step(self, params):
        self.before = {k: p.detach().clone() for k, p in params.items()}

    def after_step(self, params):
        by_module: dict[str, list[str]] = {}
        for key in params:
            by_module.setdefault(key.rpartition(".")[0], []).append(key)
        for name, keys in by_module.items():
            row = self.rows[name]
            if keys:
                change = norm(params[k].detach() - self.before[k] for k in keys)
                if math.isfinite(change):
                    row.update = change
                    if change == 0:
                        row.notes.append("No weight change")
                else:
                    row.notes.append("Nonfinite update")
        self.before.clear()

    def collect(self, result):
        backward = any(c.stage == "Gradients" for c in result.checks)
        for name, module in self.model.named_modules():
            row = self.rows[name]
            params = list(module.parameters(recurse=False))
            row.weight_bytes = sum(p.numel() * p.element_size() for p in params)
            if not row.calls:
                row.notes.append("Not called")
            if row.zeros == 1 and isinstance(module, torch.nn.ReLU):
                row.notes.append("Silent ReLU sample")
            grads = []
            for key, p in module.named_parameters(recurse=False):
                if not p.requires_grad:
                    row.notes.append(key + " frozen")
                elif backward and p.grad is None:
                    row.notes.append(key + " missing gradient")
                elif p.grad is not None:
                    grads.append(p.grad.coalesce().values() if p.grad.is_sparse else p.grad)
            if grads:
                value = norm(grads)
                if not math.isfinite(value):
                    row.notes.append("Nonfinite gradient")
                else:
                    row.grad = value
                    if value == 0:
                        row.notes.append("Zero gradient")
                    elif value < self.low:
                        row.notes.append("Small gradient")
                    elif value > self.high:
                        row.notes.append("Large gradient")


def profile(model, batches, loss_fn, optimizer=None, *, max_batches=5, dry_run=False,
            low=1e-7, high=1e3, browser=None, delivery="auto") -> Result:
    """Measure up to max_batches (inputs, targets) pairs on one copy. Stop on error."""
    if not isinstance(max_batches, int) or max_batches < 1 or not 0 <= low < high:
        raise ValueError("Require positive max_batches and 0 <= low < high")
    if dry_run and optimizer is None:
        raise ValueError("Trial updates require an optimizer")
    if delivery not in ("auto","local","snapshot","jupyter","kaggle","colab"):
        raise ValueError("Unknown delivery mode")
    py, np_state = random.getstate(), np.random.get_state()
    history: list[BatchProfile] = []
    try:
        with torch.random.fork_rng(devices=None if torch.cuda.is_initialized() else []), torch.enable_grad():
            copy, loss, opt = deepcopy((model, loss_fn, optimizer))
            original = {id(x) for x in (*model.modules(), *model.parameters(), *model.buffers())}
            if any(id(x) in original for x in (*copy.modules(), *copy.parameters(), *copy.buffers())) or (opt is not None and opt is optimizer):
                raise ValueError("Training copy shares original objects")
            if (
                opt is not None
                and hasattr(opt, "param_groups")
                and any(id(p) in original for g in opt.param_groups for p in g["params"])
            ):
                raise ValueError("Optimizer copy shares original parameters")
            for pair in islice(batches, max_batches):
                inputs, targets = deepcopy(pair)
                named = dict(inputs) if isinstance(inputs, Mapping) else {}
                args = () if isinstance(inputs, Mapping) else inputs if isinstance(inputs, tuple) else (inputs,)
                root = tree(copy)
                roll(root)
                result = Result(root=root)
                monitor = Monitor(copy, low, high)
                try:
                    monitor.attach()
                    check_batch(copy, result, args, named, targets, loss, opt, dry_run, monitor)
                finally:
                    for hook in monitor.handles:
                        hook.remove()
                monitor.collect(result)
                finish(result)
                monitor.batch.findings = [c for c in result.checks if c.status in ("error", "warning")]
                history.append(monitor.batch)
                if result.status == "error":
                    break
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
    if not history:
        raise ValueError("Supply at least one batch")
    result.profiles = history
    if browser is None:
        browser = os.environ.get("NEURATRACE_OPEN_BROWSER","").lower() not in {"0","off","false","no"}
    if browser:
        from .browser import show
        show(result, type(model).__name__, delivery)
    return result
