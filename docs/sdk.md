# Stage 5B · Inspect a PyTorch model in memory

From the repository root after uv sync --locked, pnpm -C web install --frozen-lockfile and pnpm -C web build, run this example with uv run python.

```python
import torch
import neuratrace as nt
from examples.grain_net import build

model = build()
structure = nt.inspect(model, browser=False)
print(structure.root.param_count)  # 5220
report = nt.inspect(model, torch.zeros(2, 3, 64, 64))
if report.status == "ok":
    print(report.root.out_shapes[0].shape)  # [2, 4]
else:
    print(report.error)
payload = report.model_dump_json(by_alias=True)
```

The API returns the existing schema 0.2 Result. Without inputs, it reads metadata and skips forward. For multiple arguments use inputs=(x, y), inputs={"x": x, "y": y}, or inputs=x, kwargs={"y": y}. Use inputs=() for a zero-argument forward. A failed forward can retain partial calls and a module path. Invalid model types raise TypeError. The SDK opens a local HTML snapshot and starts no server.

## Local browser behavior

The SDK attempts a new default-browser tab and writes the local file URL to standard error. Headless Linux sessions without a display or browser handler receive the link only. Open the URL on the same computer. If the viewer bundle is missing, the SDK still returns the inspection and reports build instructions. The file remains usable after Python exits. Each inspection creates a separate temporary file. Old snapshots do not update. The opening scanner runs briefly unless reduced motion is selected.

Use `browser=False` for batch jobs and sensitive models. To disable delivery by default set `NEURATRACE_OPEN_BROWSER=0`. Explicit `browser=True` overrides it. The link is available as `report.viewer_url` and omitted from JSON. It is None when no file is created.

The file contains the viewer and report metadata, including shapes, names and diagnostic messages. The SDK does not serialize tensor contents or weights directly. Custom representations and exceptions may contain confidential information. Review before sharing and delete the temporary files when finished. Browser launch depends on the local OS and its configured handler. Remote notebook delivery is outside Stage 5B.

Forward inspection runs real computation in evaluation mode without gradients. Supply compatible devices and dtypes. It deep-copies model and inputs together, so allow memory for the copy and activations. If copying fails, use structural inspection. Non-leaf inputs may require detaching. Hooks and custom model methods can have external effects. Use trusted models only. Inspect between training steps, with no concurrent RNG use. The SDK restores Python, legacy NumPy, CPU PyTorch and already initialized CUDA RNG states around the copied pass. External generators, other accelerators and custom copy behavior are outside this guarantee.

Run the focused tests with uv run python -m pytest -q tests/test_sdk.py.

## Package and runtime names

Use the same name for the distribution, import, console command and worker module. The package has no legacy alias. Use a fresh virtual environment when upgrading a pre-release checkout. Rebuild the viewer with `pnpm -C web build` before building a wheel so it includes the latest live-session marker and assets.

- Run `neuratrace --version` to verify the installed command.
- Use `NEURATRACE_BROWSER` to select a Chromium executable for browser tests.
- Set `NEURATRACE_NETWORK=1` for opt-in Hub tests or `NEURATRACE_BENCH=1` for live benchmarks.

Existing inspection JSON uses schema 0.2 and needs no conversion.
