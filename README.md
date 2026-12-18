# Neural Workbench · Phase 1

Inspect a trusted PyTorch model's architecture from a terminal. The separate React preview still displays sample data. Its parameter total now matches the included GrainNet example. The original v9 file is archived unchanged in docs.

## Inspect a model

From the project root with uv installed, run these commands. The first command prints a compact tree. The second returns JSON with every layer path, parameter shapes, counts and repeat ranges.

```sh
uv run nwb inspect examples/grain_net.py:build
uv run nwb inspect tests/fixtures/models/mini_gpt.py:build --json
uv run --extra hf nwb inspect --hf gpt2
```

The local target must be a Python file and a no-argument factory returning an nn.Module. Importing and calling a factory executes Python with your permissions. Only open trusted code. The child process has a 60-second timeout (change with --timeout). It is not a sandbox. Construction defaults to the meta device and blocks ordinary torch.load calls. Explicit device choices and custom code can still allocate memory or perform I/O.

Hugging Face mode uses the config only and disables remote code. A local config directory works offline. Use the hf extra when running HF commands. The network test is opt-in via NWB_NETWORK=1.

The empty path denotes the root. Each node counts distinct parameters in its subtree, so shared weights can appear in multiple siblings but only once at the root. Each group references the first child as its representative and includes both endpoints. Text shows one example per group. JSON retains all children. Phase 1 does not run forward or infer activation shapes. A source check warns about direct nonzero references in the top-level forward method.

## Measurements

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

Open the local URL printed by Vite. The browser download is needed for end-to-end checks only. To view the standalone prototype without installing dependencies, open docs/NeuralWorkbench-v9.html.

## Model checks

uv uses the CPU PyTorch index on Windows and Linux. macOS uses the standard wheel. No training data or model weights are required. Tests compare real CPU forwards against the checked-in JSON files. Counts include descendants, so use the root count for model totals. After intentional fixture changes, regenerate with `uv run python -m scripts.gen_golden` and review the diff.

The five bug fixtures are intentional. The syntax example cannot be parsed and the loop fixture must only be constructed inside a time-limited subprocess.

## Scope

The extracted build plan is in docs/BUILD_PLAN.md. The workflow runs on pushes and pull requests once hosted on GitHub. No publishing is configured. The temporary package name is nwb. The project license follows the plan's proposed Apache-2.0 license. The prototype retains its icon notice.
