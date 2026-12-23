# Development history and viewer checks through Stage 5D

Use `import neuratrace as nt` and `report = nt.inspect(model)` to inspect an existing PyTorch module. See the [Python SDK guide](sdk.md) for example inputs and state preservation.

Inspect a trusted PyTorch model as you edit it. Run the local server for live updates or open saved inspection JSON in the standalone viewer.

## Validate a training batch

```python
import torch
import neuratrace as nt

model = torch.nn.Linear(3, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
report = nt.validate(
    model, inputs=torch.randn(4, 3), targets=torch.tensor([0, 1, 1, 0]),
    loss_fn=torch.nn.CrossEntropyLoss(), optimizer=optimizer, dry_run=True,
)
```

Validation runs a training forward and backward on copies. The optional dry run also tries one optimizer update on the copy. Expand **Pre-training checks** to see which stages ran. **Locate** selects an affected layer. A successful batch cannot establish convergence or coverage of other data paths.

Run `uv run python examples/preflight.py` after building the viewer to compare an omitted classifier with a corrected optimizer. See the [validation guide](sdk.md#validate-a-training-batch) for limits and interpretation.

## Open a notebook inspection

Use the [example notebook](../examples/notebook_inspection.ipynb) with the installed wheel. Colab requests an HTML download, Kaggle writes an output file, and Jupyter supplies a file link. An authenticated Jupyter Server Proxy can also serve a full tab for five minutes. See [notebook configuration](sdk.md#notebook-delivery) before handling sensitive reports.

## Open a local snapshot

Install the built wheel in your PyTorch environment. From source, first run the dependency and viewer build commands below. Then run this in a local Python script. For a notebook running on your desktop, set `delivery="local"` to open its default browser.

```python
import torch
import neuratrace as nt

model = torch.nn.Sequential(torch.nn.Linear(3, 7), torch.nn.ReLU())
report = nt.inspect(model, torch.zeros(2, 3))
```

The default browser opens a self-contained snapshot. The local file link is also printed and available as `report.viewer_url`. Use `browser=False` to skip file creation and launch. Snapshots persist in the system temporary directory and may include sensitive model metadata. Delete them when finished. Use the live command below for automatic updates on file edits.

## Start a live session

From the repository root, use uv, Python 3.12, Node 24 and pnpm 11.25.0. Build the viewer on first use and after changing the web source.

```sh
uv sync --locked
pnpm -C web install --frozen-lockfile
pnpm -C web build
uv run neuratrace serve examples/grain_net.py:build --input "input:float32[1,3,64,64]" --open
```

The browser opens [the local viewer](http://127.0.0.1:8765/). Stop the server with Ctrl+C. GrainNet starts at 5,220 parameters. In a working copy, change the classifier from four to five outputs and save. The total should become 5,253 and the output should be [1,5]. Undo the edit and save again to restore the original model.

Use `uv run neuratrace serve tests/fixtures/models/mini_gpt.py:build --open` for an example that supplies its own inputs. Explicit --input arguments replace EXAMPLE_INPUT. If neither is available, live mode inspects structure alone. Repeat --input for several tensors. Add --warn-broadcast to check for vector/column broadcasts during a forward pass.

**Only serve trusted code.** The factory and imports run with your permissions in the model directory on every inspection. The worker is a separate process, not a sandbox. The server binds to 127.0.0.1 and accepts local Host and Origin values on the selected port. Do not expose it through a public proxy. Results can contain absolute source paths. Review saved JSON before sharing it.

### What happens on save

- The watcher follows the entry file and imported Python files under its directory. After a 300 ms quiet period, it launches a fresh worker. A newer change cancels obsolete work. The default timeout is 60 seconds. Use --timeout 20 or --port 8766 to override the defaults.
- The server keeps the last good model in memory. A failed run leaves that model dimmed and reports the error. Choose **Inspect partial result** to inspect any recorded tensors, then **Last good model** to return. A successful save clears the error. The viewer attempts to retain layer selection, open groups and search by module path.
- Click the file and line in the inspector to open VS Code. Source locations prefer construction sites and fall back to the class definition. Configure another registered editor, for example `--editor-url "cursor://file/{path}:{line}"`. Supported schemes include vscode, vscode-insiders, cursor, pycharm, idea and zed.
- The server serves the built viewer at /, exposes GET /api/state and sends snapshots on /ws. Each snapshot carries status, revision, result and last_good. The worker reserves stdout for one JSON result. The parent enforces deadlines and discards model logging. Schema 0.2 adds optional node.source with file and line, so older snapshots remain readable.

### Save-to-browser latency

Playwright measured 10 successive saved layer-size changes per model. Each interval starts before writing the file and ends when Chromium displays the expected parameter count. These are local Linux workspace measurements, with other checks running during part of the measurement. They are not a laptop benchmark.

| Model | Median | Maximum | Median worker interval |
| --- | ---: | ---: | ---: |
| MLP | 4.369 s | 6.586 s | 4.022 s |
| MiniGPT | 5.121 s | 11.369 s | 4.775 s |

Both medians exceeded the two-second goal here. The worker interval includes process startup, imports, inspection, serialization and shutdown. It accounts for most of the delay. The quiet period, file events and browser update together accounted for roughly 0.35 s outside that interval. The worker starts fresh for each run to avoid retaining user imports. The Phase 2 warm forward benchmark excludes process overhead.

To reproduce after installing the browser and building the app, set NEURATRACE_BENCH=1 in your environment and run `pnpm -C web exec playwright test live.ts --workers=1`. The regular suite uses a single edit per model plus failure and recovery checks.

## Open the saved-file viewer

With Node 24 and pnpm 11.25.0, run these commands from the repository root.

```sh
pnpm -C web install --frozen-lockfile
pnpm -C web dev
```

Open the URL printed by Vite. The selector includes GrainNet, MiniGPT, a small MLP, a residual CNN, a 23.6B-parameter structure and two diagnostic cases. All seven are saved inspections. The separate Design demo link opens the v9 prototype, whose graph, 3D, debugging and runtime views use simulated data.

To inspect your own file, generate a schema 0.2 result with uv in a second terminal. Choose **Open JSON** in the viewer. The browser reads the selected file locally. It does not execute Python.

```sh
uv run neuratrace inspect examples/grain_net.py:build --input "input:float32[1,3,64,64]" --json > grain.json
```

Use UTF-8 when redirecting output. In Windows PowerShell 5.1, pipe through `Set-Content -Encoding utf8 grain.json` instead of using the default redirection encoding.

- Click a row to inspect shapes, dtypes, call history and parameters. Click the model title for the root. Each row's bar shows its share of the parent. The inspector uses the entire model as its denominator.
- On MiniGPT choose × 4 to unfold the four blocks. The representative shows the first block's individual count. Use the chevrons to inspect children. Search by path or class and use Enter or Shift+Enter to visit matches.
- Focus the tree with Tab. Up and Down move, Left and Right fold or expand, Home and End jump, and Enter selects. Long outlines render a window around the visible rows.
- Choose Shape mismatch to view partial results and the failed module. Locate restores its ancestors. Ordinary changes in tensor size do not trigger an error. The hierarchy is not a tensor dependency graph.

![MiniGPT expanded](web/e2e/screenshots/mini-expanded.png)

## Reproduce the viewer checks

Run after installing the web dependencies. The type generator converts the serialized Pydantic schema into runtime validation rules and TypeScript interfaces. CI checks for drift. Only regenerate fixtures when changing the reference models or their inspection results.

```sh
uv run python scripts/gen_types.py
uv run --extra hf python scripts/gen_viewer.py
pnpm -C web test --run
pnpm -C web build
pnpm -C web exec playwright install chromium --only-shell
pnpm -C web e2e
```

The production build replaces the generated directory src/neuratrace/web_dist. To preview it locally, run `pnpm -C web exec vite preview --outDir ../src/neuratrace/web_dist`. The browser tests use the built app and refresh the screenshots under web/e2e/screenshots.

## Inspect a model

From the project root with uv installed, run these commands. The first command prints a compact tree. The second returns JSON with every layer path, parameter shapes, counts and repeat ranges.

```sh
uv run neuratrace inspect examples/grain_net.py:build
uv run neuratrace inspect tests/fixtures/models/mini_gpt.py:build --json
uv run --extra hf neuratrace inspect --hf gpt2
```

The local target must be a Python file and a no-argument factory returning an nn.Module. Importing and calling a factory executes Python with your permissions. Only open trusted code. The child process has a 60-second timeout (change with --timeout). It is not a sandbox. Construction defaults to the meta device and blocks ordinary torch.load calls. Explicit device choices and custom code can still allocate memory or perform I/O.

Hugging Face mode uses the config only and disables remote code. A local config directory works offline. Use the hf extra when running HF commands. The network test is opt-in via NEURATRACE_NETWORK=1.

The empty path denotes the root. Each node counts distinct parameters in its subtree, so shared weights can appear in multiple siblings but only once at the root. Each group references the first child as its representative and includes both endpoints. Text shows one example per group. JSON retains all children. By default the inspector skips forward execution. A source check warns about direct nonzero references in the top-level forward method.

## Trace tensor shapes

The basic inspector remains structure-only. To run a forward pass in evaluation mode without gradients, supply one of the following options. The worker uses meta tensors without loading trained weights. Only inspect trusted Python code.

```sh
uv run neuratrace inspect examples/grain_net.py:build --input "input:float32[1,3,64,64]"
uv run neuratrace inspect tests/fixtures/models/mini_gpt.py:build --forward --json
uv run neuratrace inspect tests/fixtures/models/bug_shape.py:build --forward --json
uv run neuratrace inspect tests/fixtures/models/bug_broadcast.py:build --warn-broadcast
uv run --extra hf neuratrace inspect --hf gpt2 --input "input_ids:int64[1,16]"
```

- Repeat `--input` for several keyword arguments. Use the exact forward argument names. Explicit specifications replace the entire example dictionary. Dimensions are concrete nonnegative integers. Use empty brackets for a scalar.
- With `--forward`, local models use the file's EXAMPLE_INPUT dictionary. HF configurations default to input_ids of type int64 and shape [1,128]. Some architectures need explicit inputs.
- `--warn-broadcast` implies a forward pass. It reports a possible error once per user source line when a supported binary operation combines [N] and [N,1] into [N,N] for N greater than one. A warning alone does not fail the command. This opt-in check filters common Python tensor operations before checking ATen results with torch.utils._python_dispatch.TorchDispatchMode. Custom kernels and operations hidden inside compiled code can escape it.
- The shape fixture intentionally exits with status 1. Module 1 expects 30 features but receives 20. JSON preserves the first layer's output and the failing layer's input. For nn.Sequential, a construction line can substitute for a missing user call site. Source location is best effort.

### JSON schema 0.2

The Phase 1 tree and repeat ranges remain available. Each node includes a zero-based exec_index, call_count, in_shapes and out_shapes for its first call. Calls are stored in entry order in calls, each with its own index, tensor lists and completed flag. A module with no calls has null exec_index and empty lists. Calls that started but did not return keep completed=false. An error includes module_path when known. The empty path refers to the root.

Tensor entries contain shape and dtype. Nested sequences and mappings flatten in iteration order, positional arguments first, followed by keyword values. Non-tensor leaves are omitted. Module order is not a dataflow graph. The recorder cannot infer tensor values or data-dependent result lengths. Module hooks do not describe functional operations between layers.

For example, GrainNet with a single RGB image starts at [1,3,64,64], reaches [1,16,32,32] after pooling, flattens to [1,32] and returns [1,4]. These are tensor dimensions, not classification scores.

## Measurements

Run `uv run python -m scripts.bench_shapes` to compare 40 alternating pairs of warmed MiniGPT meta forwards after five warm-up pairs. With OMP_NUM_THREADS=1 on the Phase 2 validation machine, median forward time was 16.656 ms by default and 16.897 ms with broadcast checking (+1.4%). This includes hook execution but excludes startup, construction and hook registration. System load affects the difference. The optional detector is disabled by default.

GrainNet has 448 + 4,640 + 132 = 5,220 parameters. The archived mockup overstated the total by 64. MiniGPT has 44,416 parameters and four repeated blocks.

Run `uv run --extra hf python scripts/bench_meta.py` to reproduce the Llama-style benchmark. On Linux, Python 3.12, PyTorch 2.16 CPU and Transformers 4.57.6, one run measured 23,572,403,200 parameters, 0.057 seconds construction after imports, 5.5 MiB resident growth and 346.5 MiB peak process RSS. No weights were downloaded. These measurements describe architecture construction only.

## Local setup

Use Python 3.12, uv, Node 24 and pnpm 11.25.0. Run from the extracted project folder in PowerShell or a terminal.

```sh
uv sync --locked --extra hf
pnpm -C web install --frozen-lockfile
pnpm -C web exec playwright install chromium --only-shell
uv run --extra hf python scripts/check.py
pnpm -C web dev
```

Open the local URL printed by Vite. The browser download is needed for end-to-end checks only. To view the standalone prototype without installing dependencies, open docs/NeuraTrace-v9.html.

## Model checks

uv uses the CPU PyTorch index on Windows and Linux. macOS uses the standard wheel. No training data or model weights are required. Tests compare real CPU forwards against the checked-in JSON files. Counts include descendants, so use the root count for model totals. After intentional fixture changes, regenerate with `uv run python -m scripts.gen_golden` and review the diff.

The five bug fixtures are intentional. The syntax example cannot be parsed and the loop fixture must only be constructed inside a time-limited subprocess.

## Scope

The extracted build plan is in docs/BUILD_PLAN.md. The workflow runs on pushes and pull requests once hosted on GitHub. Release automation is documented in release.md. The Python package and command are named neuratrace. The project license follows the plan's proposed Apache-2.0 license. The prototype retains its icon notice.
