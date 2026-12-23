__version__ = "0.2.0"

from .sdk import inspect, validate

__all__ = ["__version__", "inspect", "validate", "profile"]


def profile(model, batches, loss_fn, optimizer=None, **options):
    """Profile (inputs, targets) batches on one isolated model copy."""
    from ._profile import profile as run
    return run(model, batches, loss_fn, optimizer, **options)
