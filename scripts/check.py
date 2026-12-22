"""Run from the project root after installing dependencies."""

import shutil
import subprocess

for command in (
    "uv run --extra hf ruff check .",
    "uv run --extra hf mypy src",
    "uv run --extra hf neuratrace --version",
    "uv run --extra hf pytest -q",
    "pnpm -C web test --run",
    "pnpm -C web build",
    "pnpm -C web e2e",
):
    tool, *args = command.split()
    subprocess.run([shutil.which(tool) or tool, *args], check=True)
