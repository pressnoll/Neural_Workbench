import re
from collections.abc import Mapping
from contextlib import ExitStack
from time import perf_counter

import torch
from torch import nn

from neuratrace.schema import Call, Node, Result, TensorInfo

from .broadcast import CandidateFilter
from .errors import Location, diagnose


def parse(specs: list[str]) -> dict[str, torch.Tensor]:
    inputs = {}
    for spec in specs:
        match = re.fullmatch(r"([a-zA-Z_]\w*):(\w+)\[([0-9, ]*)\]", spec)
        if not match:
            raise ValueError(f"Expected name:dtype[dimensions], got {spec!r}")
        key, dtype, dims = match.groups()
        if key in inputs or dtype not in [
            "float16",
            "float32",
            "float64",
            "bfloat16",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "bool",
            "complex64",
            "complex128",
        ]:
            raise ValueError(f"Duplicate input or unsupported dtype in {spec}")
        sizes = [int(x) for x in dims.split(",")] if dims.strip() else []
        inputs[key] = torch.empty(sizes, device="meta", dtype=getattr(torch, dtype))
    return inputs


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield TensorInfo(
            shape=list(value.shape), dtype=str(value.dtype).removeprefix("torch.")
        )
    elif isinstance(value, (list, tuple, Mapping)):
        for child in value.values() if isinstance(value, Mapping) else value:
            yield from tensors(child)


def flatten(node: Node):
    yield node
    for c in node.children:
        yield from flatten(c)


def trace(
    model: nn.Module,
    result: Result,
    inputs: dict,
    watch: bool = False,
    locations: dict[int, Location] | None = None,
    *,
    args: tuple = (),
    training_output: list | None = None,
) -> float:
    assert result.root
    nodes = {n.id: n for n in flatten(result.root)}
    lookup = {id(m): nodes[path] for path, m in model.named_modules() if path in nodes}
    stack: list[tuple[nn.Module, Node, Call]] = []
    index = 0
    filename = result.loaded_files[0] if result.loaded_files else None

    # Metadata reads in hooks need no Python tensor overrides.
    def snapshot(value):
        with torch._C.DisableTorchFunction():
            return list(tensors(value))

    def before(m, args, kwargs):
        nonlocal index
        node = lookup[id(m)]
        call = Call(exec_index=index, in_shapes=snapshot((args, kwargs)))
        index += 1
        node.calls.append(call)
        node.call_count += 1
        if node.call_count == 1:
            node.exec_index = call.exec_index
            node.in_shapes = call.in_shapes
        stack.append((m, node, call))

    def after(m, args, kwargs, output):
        _, node, call = stack.pop()
        call.out_shapes = snapshot(output)
        call.completed = True
        if call is node.calls[0]:
            node.out_shapes = call.out_shapes

    if training_output is None:
        model.eval()
    else:
        model.train()
    with ExitStack() as cleanup:
        for m in model.modules():
            cleanup.callback(
                m.register_forward_pre_hook(before, with_kwargs=True).remove
            )
            cleanup.callback(m.register_forward_hook(after, with_kwargs=True).remove)
        cleanup.enter_context(torch.set_grad_enabled(training_output is not None))
        if watch:
            cleanup.enter_context(CandidateFilter(result, filename))
        start = perf_counter()
        try:
            output = model(*args, **inputs)
            if training_output is not None:
                training_output.append(output)
        except Exception as exc:  # noqa: BLE001 - preserve partial results from user code
            layer, node = (
                (stack[-1][0], stack[-1][1]) if stack else (model, result.root)
            )
            result.status = "error"
            result.error = diagnose(
                exc, layer, node, filename, (locations or {}).get(id(layer))
            )
        return perf_counter() - start
