import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn


def load(target: str) -> nn.Module:
    filename, sep, name = target.rpartition(":")
    if not sep or not name:
        raise ValueError("Expected file.py:factory")
    path = Path(filename).resolve(strict=True)
    spec = importlib.util.spec_from_file_location("_neuratrace_model", path)
    if not spec or not spec.loader:
        raise ValueError("Expected a Python source file")
    sys.path.insert(0, str(path.parent))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with (
        torch.device("meta"),
        patch.object(
            torch,
            "load",
            side_effect=RuntimeError(
                "Checkpoint loading is disabled during inspection"
            ),
        ),
    ):
        spec.loader.exec_module(module)
        model = getattr(module, name)()
    if not isinstance(model, nn.Module):
        raise TypeError("Factory must return a torch.nn.Module")
    return model
