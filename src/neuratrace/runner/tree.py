from torch import nn

from neuratrace.schema import Node, Parameter


def tree(module: nn.Module, path: str = "") -> Node:
    children = [
        tree(child, f"{path}.{name}" if path else name)
        for name, child in module.named_children()
    ]
    params = [
        Parameter(
            name=name, shape=list(p.shape), dtype=str(p.dtype).removeprefix("torch.")
        )
        for name, p in module.named_parameters(recurse=False)
    ]
    # parameters() deduplicates shared tensors within this subtree.
    return Node.model_validate(
        {
            "class": type(module).__name__,
            "id": path,
            "param_count": sum(p.numel() for p in module.parameters()),
            "own_params": params,
            "extra_repr": module.extra_repr(),
            "children": children,
        }
    )
