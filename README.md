# Neural Workbench · Phase 0

The web entry point displays the approved v9 design inside React. It uses sample data. The Python package currently exposes a version command and fixture tooling. Loading your own models and connecting them to the UI are future milestones.

## Local setup

Use Python 3.12, uv, Node 24 and pnpm 11.25.0. Run from the extracted project folder in PowerShell or a terminal.

```sh
uv sync --locked
pnpm -C web install --frozen-lockfile
pnpm -C web exec playwright install chromium --only-shell
uv run python scripts/check.py
pnpm -C web dev
```

Open the local URL printed by Vite. The browser download is needed for end-to-end checks only. To view the standalone prototype without installing dependencies, open docs/NeuralWorkbench-v9.html.

## Model checks

uv uses the CPU PyTorch index on Windows and Linux. macOS uses the standard wheel. No training data or model weights are required. Tests compare real CPU forwards against the checked-in JSON files. Counts include descendants, so use the root count for model totals. After intentional fixture changes, regenerate with `uv run python -m scripts.gen_golden` and review the diff.

The five bug fixtures are intentional. The syntax example cannot be parsed and the loop fixture must only be constructed inside a time-limited subprocess.

## Scope

The extracted build plan is in docs/BUILD_PLAN.md. The workflow runs on pushes and pull requests once hosted on GitHub. No publishing is configured. The temporary package name is nwb. The project license follows the plan's proposed Apache-2.0 license. The prototype retains its icon notice.
