# Input contract

| Entry point | Input | Execution |
| --- | --- | --- |
| Python inspect | An existing PyTorch module | Structure by default. Supplying inputs runs an evaluation copy without gradients. |
| Python validate | Module, sample inputs, targets and a callable loss | Training forward and backward on copies. Optional optimizer and dry run. |
| CLI inspect | file.py:factory or --hf configuration | Structure unless --forward, --input or --warn-broadcast requests a trace. |
| CLI serve | file.py:factory | Watches trusted files and uses explicit inputs, EXAMPLE_INPUT or structure, in that order. |

The factory takes no arguments and returns torch.nn.Module. EXAMPLE_INPUT maps forward keyword names to tensors. Each --input specifies a name, colon, dtype and shape, for example `tokens:int64[2,8]`. Repeat for multiple names. A scalar uses empty brackets. Dimensions must be nonnegative integers. Explicit inputs replace the whole example.

In Python, pass a tuple for positional arguments, a mapping for named arguments or a single tensor. Wrap a single tuple or dictionary argument in a one-element tuple. Optional kwargs can accompany positional arguments. Use inputs=() for a zero-argument call.

The schema 0.2 result contains a root module with an empty path, per-call tensor metadata, warnings and any error. The optional checks array records training outcomes. Use report.model_dump_json(by_alias=True) for viewer-compatible JSON. Older snapshots without checks remain readable. CLI failures may retain a partial trace.
