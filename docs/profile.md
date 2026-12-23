# Training profiles

Use NeuraTrace 0.2.0 with Python 3.10+ and PyTorch. See examples/profile_demo.py for a runnable example.

```python
report = nt.profile(model, batches, loss_fn, optimizer,
                    max_batches=5, dry_run=True, delivery="snapshot")
```

Each item supplies (inputs, targets). A tuple input becomes positional arguments and a mapping supplies keyword arguments. Browser delivery follows the inspection API. Pass browser=False to use report.profiles directly. Training profile in the workspace opens the batch selector. The architecture and pre-training checks reflect the final attempted batch. The per-batch findings list preserves earlier warnings. The first failed batch stops execution.

One deep copy shares references between the copied model and optimizer. Each batch is copied separately. The model keeps its current training mode. With dry_run=True the copied optimizer steps when checks pass. The update norm needs an additional temporary copy of trainable parameters. With dry_run=False the optimizer never steps, but buffers may still change across batches. The iterator advances. Use trusted code. External side effects from hooks, closures and custom copy behavior cannot be isolated.

Grad L2 combines gradients for direct parameters. Default flags mark nonzero norms below 1e-7 or above 1e3. Tune low and high for your model. A single large or small value cannot establish exploding or vanishing gradients. Missing gradients can indicate conditional routing. A frozen parameter may be deliberate. A zero ReLU sample does not prove a dead neuron.

Each leaf output contributes at most 4,096 evenly spaced elements to a histogram. Bins end at −3, −1, −0.1, 0, 0.1, 1, 3 and infinity. Blue includes zero. Skipped formats and nonfinite samples can leave missing data. Time is inclusive host time with hook overhead. Reading samples can synchronize accelerators. Logical weight and output sizes exclude allocator overhead and optimizer state. Do not sum nested outputs to estimate peak memory. Use a dedicated profiler for kernel latency or peak allocation.

Preview validation used PyTorch 2.16 CPU on Python 3.12 and 3.13. Other versions, distributed training, custom optimizers, mixed precision and GPU behavior need further testing. A successful trial does not establish convergence.
