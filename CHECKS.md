# Local validation

- Python 3.12 CPU PyTorch, pytest — 8 passed in 13.35s
- Ruff — All checks passed!
- mypy — Success: no issues found in 4 source files
- CLI — nwb 0.0.1
- Vitest — 1 passed
- TypeScript and Vite production build — passed
- Playwright — 1 passed in Chromium 158. The test clicked through all five views and checked the stage class. This is a navigation smoke test, not a visual comparison.
- GitHub Actions YAML parsed locally. Hosted CI and Python 3.10 and 3.11 remain unverified.

The Playwright CDN connection reset here. The browser test used a separately installed Chromium via NWB_BROWSER. The normal installation uses Playwright's bundled browser.
