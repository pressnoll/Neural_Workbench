import hashlib
import json

from neuratrace.schema import Node, RolledGroup


def roll(node: Node) -> str:
    """Store sibling ranges beside the original nodes. Never discard paths."""
    signatures = [roll(c) for c in node.children]
    node.groups.clear()
    i = 0
    while i < len(signatures):
        stop = i + 1
        while stop < len(signatures) and signatures[stop] == signatures[i]:
            stop += 1
        if stop - i > 1:
            first = node.children[i].id
            node.groups.append(
                RolledGroup(
                    first=first,
                    last=node.children[stop - 1].id,
                    first_index=i,
                    last_index=stop - 1,
                    count=stop - i,
                    representative=first,
                )
            )
        i = stop
    signature = [node.class_name, [p.shape for p in node.own_params], signatures]
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()
