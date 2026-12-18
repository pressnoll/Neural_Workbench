import torch
from torch import nn

EXAMPLE_INPUT = {"x": torch.ones(4), "y": torch.ones(4, 1)}


class Broadcast(nn.Module):
    def forward(self, x, y):
        return x + y


def build():
    return Broadcast()
