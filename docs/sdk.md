# Stage 5A · Inspect a PyTorch model in memory

From the repository root after uv sync --locked, run this example with uv run python.

```python
import torch
import neuratrace as nt
from examples.grain_net import build

model = build()
structure = nt.inspect(model)
print(structure.root.param_count)  # 5220
report = nt.inspect(model, torch.zeros(2, 3, 64, 64))
if report.status == "ok":
    print(report.root.out_shapes[0].shape)  # [2, 4]
else:
    print(report.error)
payload = report.model_dump_json(by_alias=True)
```

The API returns the existing schema 0.2 Result. Without inputs, it reads metadata and skips forward. For multiple arguments use inputs=(x, y), inputs={"x": x, "y": y}, or inputs=x, kwargs={"y": y}. Use inputs=() for a zero-argument forward. A failed forward can retain partial calls and a module path. Invalid model types raise TypeError. The SDK opens no browser and starts no server.

Forward inspection runs real computation in evaluation mode without gradients. Supply compatible devices and dtypes. It deep-copies model and inputs together, so allow memory for the copy and activations. If copying fails, use structural inspection. Non-leaf inputs may require detaching. Hooks and custom model methods can have external effects. Use trusted models only. Inspect between training steps, with no concurrent RNG use. The SDK restores Python, legacy NumPy, CPU PyTorch and already initialized CUDA RNG states around the copied pass. External generators, other accelerators and custom copy behavior are outside this guarantee.

Run the focused tests with uv run python -m pytest -q tests/test_sdk.py.

## Package and runtime names

Use the same name for the distribution, import, console command and worker module. The package has no legacy alias. Use a fresh virtual environment when upgrading a pre-release checkout. Rebuild the viewer with `pnpm -C web build` before building a wheel so it includes the latest live-session marker and assets.

- Run `neuratrace --version` to verify the installed command.
- Use `NEURATRACE_BROWSER` to select a Chromium executable for browser tests.
- Set `NEURATRACE_NETWORK=1` for opt-in Hub tests or `NEURATRACE_BENCH=1` for live benchmarks.

Existing inspection JSON uses schema 0.2 and needs no conversion.
