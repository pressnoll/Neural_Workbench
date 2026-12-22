"""Compare paired warm forwards with and without optional dispatch."""

from statistics import median

import torch

from neuratrace.runner.shapes import trace
from neuratrace.runner.tree import tree
from neuratrace.schema import Result
from tests.fixtures.models import mini_gpt


def main():
    with torch.device("meta"):
        model = mini_gpt.build()
    inputs = {k: v.to("meta") for k, v in mini_gpt.EXAMPLE_INPUT.items()}
    root = tree(model)

    def sample(watch):
        result = Result(root=root.model_copy(deep=True))
        with torch.device("meta"):
            seconds = trace(model, result, inputs, watch)
        assert result.status == "ok" and not result.warnings
        return seconds * 1000

    for _ in range(5):
        sample(False)
        sample(True)
    times = {True: [], False: []}
    for i in range(40):
        for enabled in (bool(i % 2), not bool(i % 2)):
            times[enabled].append(sample(enabled))
    off, on = median(times[False]), median(times[True])
    print(
        f"MiniGPT, 40 paired runs: {off:.3f} ms off, {on:.3f} ms on, {(on / off - 1) * 100:.1f}% overhead"
    )


if __name__ == "__main__":
    main()
