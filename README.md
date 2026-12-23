# NeuraTrace

NeuraTrace lets you inspect a PyTorch model in a browser and check a training batch before a long run. Follow tensor shapes through the layers, see which parameters receive gradients, and jump to the layer behind an error. The installed package includes the viewer and runs without Node.

![GrainNet with a classifier omitted from the optimizer](https://raw.githubusercontent.com/pressnoll/Neural_Workbench/main/docs/preflight.png)

## Quickstart

Use a Python 3.10–3.13 virtual environment. Keep your existing compatible PyTorch build, or install the CPU build below. Run from the folder containing the downloaded 0.1.0 wheel.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ./neuratrace-0.1.0-py3-none-any.whl
python -c "import torch, neuratrace as nt; nt.inspect(torch.nn.Linear(3, 2), torch.ones(1, 3))"
```

Expect eight parameters and output shape [1, 2]. On a desktop, rerun the command from the same folder to update the open browser tab. Open the printed URL if needed. Each run replaces the saved report at `report.viewer_path`. Use `delivery="snapshot"` for separate offline copies. Use `browser=False` to skip saving and opening a report.

## Check one training batch

```python
import torch
import neuratrace as nt

model = torch.nn.Linear(3, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
report = nt.validate(
    model, inputs=torch.randn(4, 3), targets=torch.tensor([0, 1, 1, 0]),
    loss_fn=torch.nn.CrossEntropyLoss(), optimizer=optimizer, dry_run=True,
)
```

Validation runs forward and backward on copies. The optional dry run also attempts a copied optimizer step. Review warnings even if the overall status is OK. A single batch cannot predict convergence.

## Inspect a file

The source distribution includes the examples. Run from its extracted directory after installing the wheel.

```sh
neuratrace serve examples/mlp.py:build --open
```

Supply a trusted Python file and a zero-argument factory returning a module. The live viewer uses the file's EXAMPLE_INPUT dictionary if available. Explicit inputs such as `--input "input:float32[2,10]"` replace it. Repeat the flag for multiple arguments. Use `neuratrace inspect examples/mlp.py:build --forward --json` for a single trace.

## Privacy and limits

There is no built-in telemetry. Python factories, imports, forward methods and hooks execute with your permissions. Only inspect trusted code. The local server listens on loopback. Reports may contain source paths, error messages and model details. Remove notebook reports before sharing. Hub configuration lookup can contact Hugging Face when requested.

PyTorch only. The file runner uses meta tensors, so operations that depend on real values may fail. Module calls show execution order and nesting. They do not reconstruct arbitrary dataflow edges. Training checks require real samples and enough memory for copies.

## Guides

[Quickstart](docs/quickstart.md) · [Inputs](docs/input-contract.md) · [Python SDK and notebooks](docs/sdk.md) · [Limitations](docs/limitations.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Roadmap

The 0.1.0 candidate covers inspection, live file changes, standalone and notebook reports, and training diagnostics. Remaining validation includes hosted notebooks, broader hardware testing and release verification. See the [release checklist](docs/release.md) and [changelog](CHANGELOG.md).

Apache-2.0. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.txt).
