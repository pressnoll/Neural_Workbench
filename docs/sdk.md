# Stage 5D · Inspect a PyTorch model in memory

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

The API returns the existing schema 0.2 Result. Without inputs, it reads metadata and skips forward. For multiple arguments use inputs=(x, y), inputs={"x": x, "y": y}, or inputs=x, kwargs={"y": y}. Use inputs=() for a zero-argument forward. A failed forward can retain partial calls and a module path. Invalid model types raise TypeError.

## Local browser behavior

On a desktop, the first inspection starts a loopback viewer and asks the default browser to open it. Run `nt.inspect` or `nt.validate` again from the same working directory to update that tab, even from a new Python process. A failed run shows its own diagnostics. A successful rerun replaces them. Different working directories have independent viewers.

If the tab closes, the next inspection opens another. The viewer exits after five minutes without a connected tab. The printed URL works while the viewer runs. Keep it private because anyone with local access and the URL can read the report. The HTML at `report.viewer_path` works offline after shutdown. Each run overwrites that folder's latest report under `~/.cache/neuratrace/<folder hash>/latest.html`. Set `NEURATRACE_WORKSPACE_DIR` to change the cache root. Delete the file to clear the saved report.

Use `delivery="snapshot"` for an independent temporary HTML file per call. Headless Linux sessions without a display or browser handler receive a file link. Startup failures also fall back to a snapshot. Notebook auto-detection keeps its existing delivery behavior. Use `delivery="local"` to select the desktop workflow on a local notebook kernel.

Use `browser=False` for batch jobs and sensitive models. To disable delivery by default set `NEURATRACE_OPEN_BROWSER=0`. Explicit `browser=True` overrides it. The link is available as `report.viewer_url` and omitted from JSON. It is None when no file is created.

The file contains the viewer and report metadata, including shapes, names and diagnostic messages. The SDK does not serialize tensor contents or weights directly. Custom representations and exceptions may contain confidential information. Review before sharing and delete the temporary files when finished. Browser launch depends on the local OS and its configured handler.

Forward inspection runs real computation in evaluation mode without gradients. Supply compatible devices and dtypes. It deep-copies model and inputs together, so allow memory for the copy and activations. If copying fails, use structural inspection. Non-leaf inputs may require detaching. Hooks and custom model methods can have external effects. Use trusted models only. Inspect between training steps, with no concurrent RNG use. The SDK restores Python, legacy NumPy, CPU PyTorch and already initialized CUDA RNG states around the copied pass. External generators, other accelerators and custom copy behavior are outside this guarantee.

Run the focused tests with uv run python -m pytest -q tests/test_sdk.py.

## Package and runtime names

Use the same name for the distribution, import, console command and worker module. The package has no legacy alias. Use a fresh virtual environment when upgrading a pre-release checkout. Rebuild the viewer with `pnpm -C web build` before building a wheel so it includes the latest live-session marker and assets.

- Run `neuratrace --version` to verify the installed command.
- Use `NEURATRACE_BROWSER` to select a Chromium executable for browser tests.
- Set `NEURATRACE_NETWORK=1` for opt-in Hub tests or `NEURATRACE_BENCH=1` for live benchmarks.

Existing inspection JSON uses schema 0.2 and needs no conversion.

## Notebook delivery

Use the same call in a running notebook. The model stays in the kernel. The SDK sends the viewer only the completed inspection metadata. Rerun the cell to refresh it.

```python
report = nt.inspect(model, inputs=batch)
print(report.viewer_path)
```

| Environment | Delivery | Recovery |
| --- | --- | --- |
| Google Colab | Requests a download through google.colab.files | Download the saved HTML from Files if the prompt is blocked. |
| Kaggle | Writes to /kaggle/working when available | Find the printed filename in the output file browser. Download before leaving the session. |
| Jupyter | Offers a file link in the working directory | Use the file browser if the frontend previews or sanitizes HTML. Download and open in a browser. |
| Configured Jupyter Server Proxy | Adds a temporary Open NeuraTrace link | The saved HTML remains available independently. |

The default `delivery="auto"` uses kernel and platform signals. Override with `delivery="colab"`, `"kaggle"`, `"jupyter"` or `"local"`. Local means the computer running Python. A remote kernel cannot launch your desktop browser directly. Notebook and file-browser permissions vary. Use a writable directory visible to your frontend. A read-only directory produces a warning and retains the structured result. Set `browser=False` to suppress files, downloads and links.

**Privacy.** The notebook directory may be shared, synchronized or published. Inspect reports before sharing. Delete unneeded files and clear cell outputs before publishing a notebook. Kaggle may include files in saved outputs. The five-minute expiry applies only to the proxy, never to saved files or already loaded pages.

### Optional Jupyter proxy

Use an authenticated Jupyter server with [Jupyter Server Proxy](https://jupyter-server-proxy.readthedocs.io/en/latest/arbitrary-ports-hosts.html) enabled, HTTPS for remote access and a kernel sharing the server's loopback network. Set the trusted base path in the kernel only after verifying those conditions.

```python
import os
os.environ["NEURATRACE_JUPYTER_BASE"] = "/"  # or a path such as "/user/alex/"
report = nt.inspect(model, delivery="jupyter")
```

Use the server prefix before lab or tree. Include both slashes and omit hostnames, query strings, and tokens. The SDK validates the path syntax. It cannot verify your frontend's authentication configuration. Remove the variable to return to file-only mode. An unavailable or blocked proxy may yield a broken link. Use the file in that case.

Each session serves one read-only snapshot at a random path on 127.0.0.1 for up to five minutes while the kernel runs. The notebook server supplies authentication. Anyone with the URL and network access to the loopback listener may read the snapshot. Do not enable on untrusted shared hosts. The viewer URL is a relative proxy path or None in notebooks. Both viewer_path and viewer_url are excluded from serialized report JSON.

## Validate a training batch

Use `nt.validate(model, inputs, targets, loss_fn, optimizer=None, *, dry_run=False, kwargs=None, browser=None, delivery="auto")` with a trusted PyTorch module and a representative batch. The reporting and delivery options match `inspect`. This API executes real forward and backward computation even when dry_run is false. Use `nt.inspect` for structure or evaluation only.

```python
import torch
import neuratrace as nt

model = torch.nn.Linear(3, 2)
batch = torch.tensor([[1., 0., 2.], [0., 1., 1.]])
labels = torch.tensor([0, 1])
opt = torch.optim.Adam(model.parameters(), lr=0.001)
report = nt.validate(model, batch, labels, torch.nn.CrossEntropyLoss(),
                     optimizer=opt, dry_run=True, browser=False)
for check in report.checks:
    print(check.stage, check.status, check.module_path, check.message)
```

| Check | How to interpret it |
| --- | --- |
| Forward | Runs the copied model in training mode. Uses the existing layer trace for call order, tensor shapes and partial failures. Checks a single tensor output for NaN or infinity. |
| Loss | Calls loss_fn(output, targets). Requires a finite, real, zero-dimensional tensor. Checks common regression shape mismatches and class index bounds for cross-entropy and NLL. For multiple outputs use a callable to select and combine outputs. |
| Gradients | Backpropagates to trainable model parameters. Non-finite gradients, a detached loss or no reachable parameters fail. Missing or zero gradients on individual tensors are warnings. Conditional branches and inactive units can legitimately produce these. |
| Optimizer | Checks trainable parameter coverage, duplicates, foreign parameters and group learning rates. A zero rate is a warning. Omission is an error under the single-optimizer assumption. Freeze intentionally excluded layers or review the result if using multiple optimizers. |
| Step | Only with dry_run=True and an optimizer. Tries a single copied step if no earlier errors occurred, then checks trainable weights for finiteness. A pass does not establish that weights changed, that loss improved or that optimizer state is healthy. |

Checks have status pass, warning, error or skipped. A warning alone leaves report.status equal to ok. Inspect report.checks to distinguish warnings from clean results. The first error appears in report.error. Missing prerequisites and unrequested steps are marked skipped. The viewer accepts older schema 0.2 snapshots without checks.

### Scope and isolation

The model, inputs, targets, loss and optimizer are deep-copied together to retain normal parameter bindings. Copies, gradients, activations and optimizer state require extra memory. Use a small batch with sufficient examples for training-mode layers. Run between training steps, outside inference mode. Standard PyTorch modules and optimizers are the intended scope. Use matching devices and dtypes.

Use trusted, copyable objects. Functions can close over original tensors. Hooks, custom copy implementations, external state, device faults and side effects are outside the isolation guarantee. Closure-based optimizers, distributed wrappers, mixed-precision schedules and multiple optimizer loops are not reproduced. This is a one-batch diagnostic. It cannot predict training stability, accuracy, memory use on larger batches or generalization.

Reports include a rounded scalar loss and may include parameter names and exception details. Set browser=False to avoid snapshot files. Clear shared notebook output before publication.

## Viewing the same inspection

The view picker switches the current report in place. **Architecture** lists modules with their inputs, outputs and parameter counts. **2D** maps parent and child modules. Its connectors represent nesting. **3D** shows recorded module calls in order, including repeated calls and containers. Drag to rotate, flick to orbit, press S to stop, Shift-drag to pan and scroll to zoom. Adjust Spacing to separate the stacks. Select a stack or numbered call to inspect its dimensions and parameters alongside the model. Escape returns to the full scene. The grids illustrate tensor shapes and do not show measured activations. Structure-only inspections use module order.

Search and **Locate** share a layer selection across views. A module that did not run has no block in a recorded trace. The 2D hierarchy still includes it. The error inspector explains what failed. An optimizer that references tensors outside the model while missing current weights is consistent with replacing a layer after optimizer creation. A single batch cannot establish the actual edit history.

In 3D, **Adaptive** starts with module groups, switches to layer types as you zoom in, then shows paths and first-output shapes. Click a **+** to expand a group and **−** to collapse it. Hover over a layer for a quick look or click to inspect. The tag menu also offers **Groups**, **Layer types**, **Tensor shapes** and **Off**. Labels that would overlap are hidden. The numbered strip remains available for precise selection.

In 3D, flow starts automatically for traces with multiple calls unless reduced motion is enabled. See [Training profiles](profile.md) for multi-batch diagnostics.
