# NeuraTrace

Inspect a PyTorch model in your browser. Follow tensor shapes through layers, locate a failed forward pass, and check whether your optimizer includes every trainable parameter.

![NeuraTrace highlights a classifier missing from the optimizer](https://raw.githubusercontent.com/pressnoll/Neural_Workbench/main/docs/preflight.png)

## Install

Use a Python 3.10–3.13 virtual environment with PyTorch installed. The wheel includes the browser viewer.

```sh
python -m pip install --upgrade neuratrace
```

<details>
<summary>Building from a GitHub checkout</summary>

With Node 24 and pnpm 11.25.0 installed, run these commands from the repository root.

```sh
pnpm -C web install --frozen-lockfile
pnpm -C web build
python -m pip install .
```

</details>

## Inspect a model

```python
import torch
import neuratrace as nt

model = torch.nn.Linear(3, 2)
inputs = torch.ones(1, 3)
report = nt.inspect(model, inputs)
```

The viewer should show **8 parameters** and an output shape of **[1, 2]**. Replace the example model and input with your own. Omit `inputs` to inspect the architecture without running a forward pass.

On desktop, rerun from the same folder to update the open tab. If the browser doesn't open, follow the printed link. Each update replaces the offline report at `report.viewer_path`. Use `delivery="snapshot"` for separate copies or `browser=False` to skip saving and opening a report.

## Check a training batch

Continue with the model and input above.

```python
report = nt.validate(
    model,
    inputs=inputs,
    targets=torch.tensor([1]),
    loss_fn=torch.nn.CrossEntropyLoss(),
    optimizer=torch.optim.Adam(model.parameters()),
    dry_run=True,
)
```

Open **Pre-training checks** to review loss, gradients and optimizer coverage. Select **Locate** to jump to an affected layer. Validation uses copies, so allow extra memory. `dry_run=True` also tests one optimizer step on the copy.

## Profile training

In version 0.2.0, choose **3D** to see automatic flow through recorded calls. The speed selector adjusts the animation. Reduced motion disables automatic playback.

```python
report = nt.profile(
    model, batches, loss_fn, optimizer, max_batches=5, dry_run=True
)
```

Pass an iterable of (inputs, targets) pairs. Choose **Training profile** to compare gradients, activation samples and weight updates across trial batches. [Example](examples/profile_demo.py) · [Metrics and limitations](docs/profile.md)

## Watch a Python file

From the repository root, run the example below. Save changes to the model to refresh the viewer.

```sh
neuratrace serve examples/mlp.py:build --open
```

For your own file, replace `examples/mlp.py:build` with the file path and the name of a zero-argument function that returns your model.

**Privacy and safety** — Only inspect trusted code. Reports can include local paths, model details and error messages. Review them before sharing.

[Python SDK and notebooks](docs/sdk.md) · [Input formats](docs/input-contract.md) · [Limitations](docs/limitations.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0 license](LICENSE)
