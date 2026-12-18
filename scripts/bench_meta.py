"""CPU process memory, including the Python runtime. No checkpoint is used."""

import sys
import time

import psutil
import torch
from transformers import LlamaConfig, LlamaForCausalLM

proc = psutil.Process()
cfg = LlamaConfig(
    hidden_size=5120,
    num_hidden_layers=40,
    intermediate_size=32768,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=131072,
    tie_word_embeddings=False,
)
before = proc.memory_info().rss
start = time.perf_counter()
with torch.device("meta"):
    model = LlamaForCausalLM(cfg)
elapsed = time.perf_counter() - start
assert all(p.is_meta for p in model.parameters())
if sys.platform == "win32":
    peak = proc.memory_info().peak_wset
else:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
print(
    f"{sum(p.numel() for p in model.parameters()):,} parameters, {elapsed:.3f}s build, {(proc.memory_info().rss - before) / 2**20:.1f} MiB RSS growth, {peak / 2**20:.1f} MiB peak RSS"
)
