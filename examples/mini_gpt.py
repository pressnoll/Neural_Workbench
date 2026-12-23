import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

EXAMPLE_INPUT = {"tokens": torch.arange(16).reshape(2, 8)}


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.qkv = nn.Linear(32, 96)
        self.proj = nn.Linear(32, 32)
        self.ff = nn.Sequential(
            nn.LayerNorm(32), nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)
        )

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        x = x + self.proj(scaled_dot_product_attention(q, k, v, is_causal=True))
        return x + self.ff(x)


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(128, 32)
        self.position = nn.Embedding(64, 32)
        self.blocks = nn.Sequential(*(Block() for _ in range(4)))
        self.head = nn.Linear(32, 128, bias=False)

    def forward(self, tokens):
        x = self.embedding(tokens) + self.position(
            torch.arange(tokens.size(1), device=tokens.device)
        )
        return self.head(self.blocks(x))


def build():
    return TinyGPT()
