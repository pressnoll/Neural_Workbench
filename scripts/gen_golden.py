import json
from importlib import import_module
from pathlib import Path

import torch

GOOD = ("mlp", "cnn_skip", "mini_gpt")
OUT = Path(__file__).resolve().parents[1] / "tests/fixtures/expected"


def record(name):
    fixture = import_module("tests.fixtures.models." + name)
    with torch.device("cpu"):
        model = fixture.build().eval()
    data = {}

    def capture(path):
        def hook(module, args, kwargs, result):
            data[path] = {
                "inputs": [list(t.shape) for t in (*args, *kwargs.values())],
                "input_dtypes": [
                    str(t.dtype).removeprefix("torch.")
                    for t in (*args, *kwargs.values())
                ],
                "output_dtype": str(result.dtype).removeprefix("torch."),
                "output": list(result.shape),
                "parameters": sum(t.numel() for t in module.parameters()),
            }

        return hook

    for path, module in model.named_modules():
        module.register_forward_hook(capture(path or "<root>"), with_kwargs=True)
    with torch.no_grad():
        model(**fixture.EXAMPLE_INPUT)
    return data


if __name__ == "__main__":
    for name in GOOD:
        (OUT / (name + ".json")).write_text(
            json.dumps(record(name), indent=2, sort_keys=True) + "\n"
        )
