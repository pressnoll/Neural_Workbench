import torch
from torch import nn


def load(name: str) -> nn.Module:
    try:
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
    except ImportError as exc:
        raise ImportError(
            "Install the optional dependencies with python -m pip install 'neuratrace[hf]'"
        ) from exc
    config = AutoConfig.from_pretrained(name, trust_remote_code=False)
    causal = any(
        a.endswith(("ForCausalLM", "LMHeadModel")) for a in config.architectures or []
    )
    factory = AutoModelForCausalLM if causal else AutoModel
    with torch.device("meta"):
        return factory.from_config(config, trust_remote_code=False)
