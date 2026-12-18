import torch
from torch import nn

EXAMPLE_INPUT = {"x": torch.ones(4)}


class Dynamic(nn.Module):
    def forward(self, x):
        return x.nonzero()


def build():
    return Dynamic()
