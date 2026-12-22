"""In-process inspection for trusted PyTorch modules."""

import os
import random
from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from .notebook import Delivery
from .schema import LoaderError, Result

if TYPE_CHECKING:
    from torch import nn


def inspect(
    model: "nn.Module",
    inputs: Any = None,
    *,
    kwargs: Mapping[str, Any] | None = None,
    warn_broadcast: bool = False,
    browser: bool | None = None,
    delivery: Delivery = "auto",
) -> Result:
    """Read structure, optionally tracing a copied model on example inputs.

    A tuple supplies positional arguments and a mapping supplies named ones.
    Wrap a single dictionary or tuple argument in a one-element tuple.
    Pass inputs=() to run a zero-argument forward.
    Delivery defaults to auto. Use local, jupyter, colab or kaggle to override.
    Set browser=False to skip both snapshot creation and browser launch.
    """
    if delivery not in ("auto", "local", "jupyter", "kaggle", "colab"):
        raise ValueError("Unknown NeuraTrace delivery mode")
    result = _inspect(model, inputs, kwargs, warn_broadcast)
    if browser is None:
        browser = os.environ.get("NEURATRACE_OPEN_BROWSER", "").lower() not in {
            "0",
            "off",
            "false",
            "no",
        }
    if browser:
        from .browser import show

        show(result, type(model).__name__, delivery)
    return result


def _inspect(
    model: "nn.Module",
    inputs: Any,
    kwargs: Mapping[str, Any] | None,
    warn_broadcast: bool,
) -> Result:
    import numpy as np
    import torch

    from .runner.rolling import roll
    from .runner.shapes import trace
    from .runner.tree import tree

    if not isinstance(model, torch.nn.Module):
        raise TypeError("Expected a torch.nn.Module instance")
    if isinstance(inputs, Mapping):
        if kwargs is not None:
            raise TypeError("Supply named inputs only once")
        kwargs, inputs = inputs, ()

    result = Result()
    hint = "Check that module parameters are initialized and accessible."
    try:
        root = tree(model)
        roll(root)
        result.root = root
        if inputs is None and kwargs is None:
            return result

        args = (
            () if inputs is None else inputs if isinstance(inputs, tuple) else (inputs,)
        )
        named = dict(kwargs or {})
        hint = "Forward inspection requires a copyable model and inputs. Try inspect(model) for structure only."
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            devices: list[int] | None = None if torch.cuda.is_initialized() else []
            with torch.random.fork_rng(devices=devices):
                replica, args, named = deepcopy((model, args, named))
                original_ids = {id(x) for x in model.modules()}
                if any(id(m) in original_ids for m in replica.modules()):
                    raise ValueError("Copy shares modules with the original model")
                hint = "Check the forward arguments, devices and tensor shapes."
                trace(replica, result, named, warn_broadcast, args=args)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
    except Exception as exc:  # noqa: BLE001 - user model and copy boundary
        result.status = "error"
        result.error = LoaderError(type=type(exc).__name__, message=str(exc), hint=hint)
    return result
