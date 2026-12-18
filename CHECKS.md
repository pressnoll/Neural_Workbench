# Phase 0 validation

- Python 3.12 CPU PyTorch, pytest — 8 passed in 13.35s
- Ruff — All checks passed!
- mypy — Success: no issues found in 4 source files
- CLI — nwb 0.0.1
- Vitest — 1 passed
- TypeScript and Vite production build — passed
- Playwright — 1 passed in Chromium 158. The test clicked through all five views and checked the stage class. This is a navigation smoke test, not a visual comparison.
- GitHub Actions YAML parsed locally. Hosted CI and Python 3.10 and 3.11 remain unverified.

The Playwright CDN connection reset here. The browser test used a separately installed Chromium via NWB_BROWSER. The normal installation uses Playwright's bundled browser.

## Phase 1 local validation

Python 3.12 with the hf extra. 18 passed, 1 skipped in 57.29s. The skipped test requires opt-in access to the public Hugging Face Hub. The local GPT-2 configuration matched the CPU count. Ruff passed and mypy reported no issues in 10 source files. The lockfile check passed.

Vitest passed (1 test), TypeScript and Vite built successfully, and the Playwright navigation test passed with Chromium. Hosted CI and other Python versions are unverified. See README.md for benchmark results.
