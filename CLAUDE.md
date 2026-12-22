 # Commands
 - Install: uv sync && pnpm -C web install
 - Python tests: uv run pytest -q   (one file: uv run pytest
 tests/test_tree.py -q)
 - Lint and types: uv run ruff check . && uv run mypy src
 - Web tests: pnpm -C web test --run
 - Web typecheck: pnpm -C web exec tsc --noEmit
 - Regenerate TypeScript types from the schema: uv run python
 scripts/gen_types.py


 # Conventions
 - Pydantic models in src/neuratrace/schema.py are the source of truth. Never hand-
 edit web/src/generated/.
 - User code runs only in a subprocess (neuratrace.runner) with a timeout. Never
 import user files in the server process.
 - Everything must work on CPU with no weights. Build models under
 torch.device("meta").
 - A shape claim needs a differential test: compare meta-device shapes with a
 real CPU run on a small fixture.
 - The server binds to 127.0.0.1 only.


 # Gotchas
 - Meta tensors cannot be moved to CPU or CUDA. Value-dependent ops such as
 item() and nonzero() fail on them.
 - Tied weights: count each parameter once.
 - Hugging Face models may fail a meta forward pass. Report the failure, do
 not crash.

