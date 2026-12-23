# First inspection

Use the wheel in a fresh environment with a compatible PyTorch installation. The browser assets are already packaged. For a CPU setup on Linux, run the following from the directory containing the wheel.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ./neuratrace-0.1.0-py3-none-any.whl
neuratrace --version
python -c "import torch, neuratrace as nt; nt.inspect(torch.nn.Linear(3, 2), torch.ones(1, 3))"
```

Check for version 0.1.0, eight parameters and a [1, 2] output. On a desktop, rerun the command from the same folder to update the open browser tab. Open the printed URL if needed. Each run replaces the saved report at `report.viewer_path`. Use `delivery="snapshot"` for separate offline copies.

For automatic updates on file saves, extract the source archive and run `neuratrace serve examples/mlp.py:build --open` from its root. The five layers should produce [2, 4]. Change the final output width to five and save. Confirm [2, 5], undo the edit and stop the server with Ctrl+C.

Try [preflight.py](../examples/preflight.py) to see why an optimizer can miss a classifier despite healthy gradients. For notebook delivery, see the [SDK guide](sdk.md).
