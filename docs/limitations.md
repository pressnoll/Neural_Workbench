# What an inspection establishes

- Structural inspection describes registered PyTorch modules. Functional operations and branches outside them can be invisible. A call sequence is not a complete dataflow graph.
- The CLI constructs models on the meta device by default. Dynamic output sizes, value-based branching and unsupported kernels can fail. Explicit device choices and arbitrary user code can allocate memory.
- In-memory execution requires copyable models and inputs. Custom hooks, closures, external state and concurrent training can bypass isolation. A model copy plus optimizer state, activations and gradients can exceed available memory.
- Validation covers one batch and one optimizer. Missing or zero gradients may be intentional. Multiple optimizers, closure-based steps, distributed training and precision schedules are outside this check. Passing does not guarantee learning.
- GPU behavior and hosted Colab and Kaggle sessions still require direct verification. Notebook download and proxy policies vary. A remote kernel cannot directly open a desktop browser.
- The optional Hugging Face path reads model configuration. It does not validate checkpoint contents. Remote model code is disabled.
