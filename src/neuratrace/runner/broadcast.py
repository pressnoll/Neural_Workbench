from torch import Tensor
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from neuratrace.schema import Result

from .errors import location


class BroadcastWatch(TorchDispatchMode):
    def __init__(self, result: Result, filename: str | None):
        super().__init__()
        self.result = result
        self.filename = filename
        self.seen: set[tuple[str, int]] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if len(args) < 2 or not isinstance(out, Tensor) or out.ndim != 2:
            return out
        a, b = args[:2]
        if not isinstance(a, Tensor) or not isinstance(b, Tensor):
            return out
        if a.ndim == 2:
            a, b = b, a
        if a.ndim != 1 or b.ndim != 2 or a.numel() < 2:
            return out
        n = a.numel()
        if b.shape != (n, 1) or out.shape != (n, n) or func._schema.name not in OPS:
            return out
        loc = location(self.filename)
        if loc and loc not in self.seen:
            self.seen.add(loc)
            self.result.warnings.append(
                {
                    "kind": "broadcast",
                    "file": loc[0],
                    "line": loc[1],
                    "message": f"({n},) and ({n}, 1) broadcast to ({n}, {n}). Check whether pairwise results are intended.",
                }
            )
        return out


OPS = {
    "aten::" + name
    for name in [
        "add",
        "sub",
        "mul",
        "div",
        "pow",
        "maximum",
        "minimum",
        "eq",
        "ne",
        "gt",
        "lt",
        "ge",
        "le",
        "remainder",
        "floor_divide",
    ]
}

# Avoid dispatching every operation in linear layers, norms and attention.
# Only binary calls with a vector and a column need an ATen result check.


class CandidateFilter(TorchFunctionMode):
    def __init__(self, result, filename):
        self.watch = BroadcastWatch(result, filename)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if getattr(func, "__name__", "").split(".", 1)[0] in BINARY:
            values = tuple(args) + tuple((kwargs or {}).values())
            operands = [v for v in values if isinstance(v, Tensor)]
            if len(operands) >= 2 and {operands[0].ndim, operands[1].ndim} == {1, 2}:
                with self.watch:
                    return func(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))


BINARY = {name.split("::")[1] for name in OPS} | {
    "__rsub__",
    "__rdiv__",
    "__rpow__",
    "multiply",
    "divide",
    "subtract",
    "true_divide",
    "__floordiv__",
    "__mod__",
    "__rmod__",
    "__rfloordiv__",
}
