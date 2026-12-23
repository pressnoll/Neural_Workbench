import torch
from torch import nn

EXAMPLE_INPUT = {"input": torch.zeros(2, 10)}


def build():
    return nn.Sequential(
        nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4)
    )
