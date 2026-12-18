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

## Phase 2 local validation

Python 3.12 with PyTorch 2.16 CPU and Transformers 4.57.6. The full pytest run reported 33 passed, 1 skipped in 65.63 seconds. Only the opt-in Hub test was skipped. Ruff lint and formatting passed. Mypy found no issues in 13 source files.

CPU and meta tensor shapes and dtypes matched on the MLP, residual CNN, MiniGPT and locally configured two-layer GPT-2. Tests cover shared calls, nested outputs, CLI input precedence, error paths with partial results, hook cleanup, unsupported configurations, duplicate warnings and normal attention broadcasts. The shape fixture identifies module 1 at line 8. The broadcast fixture warns once at line 9. GrainNet returns [1,4] for [1,3,64,64]. These are backend checks. No live UI connection is included in Phase 2.

## Phase 3 local validation

The viewer loads seven CLI fixtures. Repeated generation of the serialized schema and TypeScript interfaces produced matching SHA-256 checksums. Ruff passed and checked formatting for 40 files. TypeScript and the production Vite build passed. Vitest passed 11 tests. Playwright passed four Chromium tests against src/nwb/web_dist, including local imports, invalid file handling, keyboard navigation and a 390 px dark layout.

The 23,572,403,200-parameter example rendered 43 descendant elements in the outline at first paint, below the 300-element limit. It stayed below 300 after expanding all and jumping to the final layer. This counts outline elements only.

Visual review at 1280 × 720 found the collapsed MiniGPT representative labelled × 4, the expanded qkv projection with 3,168 parameters and its weight and bias table, and the second Linear outlined in red with its last input and no fabricated output. Parameter bars and scrolled row alignment were corrected before the final screenshots. The narrow search prompt also fits the mobile layout. This phase reads snapshots only.
