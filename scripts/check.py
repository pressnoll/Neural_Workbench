"""Run from the project root after installing dependencies."""

import shutil
import subprocess

for command in (
    "uv run ruff check .",
    "uv run mypy src",
    "uv run nwb --version",
    "uv run pytest -q",
    "pnpm -C web test --run",
    "pnpm -C web build",
    "pnpm -C web e2e",
):
    tool, *args = command.split()
    subprocess.run([shutil.which(tool) or tool, *args], check=True)
