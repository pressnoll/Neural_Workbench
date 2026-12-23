# Changelog

## 0.1.0 · Unreleased

- Reuse a local browser tab across Python runs from the same working directory and retain the latest report offline.
- Inspect PyTorch modules in memory with neuratrace.inspect or from a trusted file using the CLI.
- View nested layers, repeated modules, parameter counts, tensor shapes and partial failure traces in an offline or live browser workspace.
- Deliver snapshots through local Python, notebook files and optional Jupyter Server Proxy links.
- Validate a sample training batch with loss, gradient, optimizer and optional copied-step checks. Jump from a diagnostic to the affected module.
- Bundle browser assets in the wheel and source distribution. Include the optional hf extra for configuration-based inspection.

Earlier development builds used a different package name. Use `import neuratrace as nt` and the `neuratrace` command. For limitations see docs/limitations.md.
