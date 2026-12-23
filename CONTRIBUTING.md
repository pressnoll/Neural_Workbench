# Contributing to NeuraTrace

Start with a small reproducible case. Use synthetic inputs and share only code you can publish. Describe expected and observed behaviour, the relevant Python and PyTorch versions and how the change is tested.

Use Python 3.12, uv, Node 24 and pnpm 11.25.0 from the repository root. Install the locked dependencies, regenerate the viewer contract and run the checks.

```sh
uv sync --locked --extra hf
pnpm -C web install --frozen-lockfile
uv run --extra hf python scripts/gen_types.py
pnpm -C web exec playwright install chromium --only-shell
python scripts/check.py
```

Edit the Python schema first and regenerate the TypeScript files. Include focused regression tests, preserve trusted-code warnings and compare shape claims against real CPU examples. Keep model weights, private snapshots and generated browser assets out of commits. Review regenerated screenshots before including them. Report vulnerabilities privately under SECURITY.md.
