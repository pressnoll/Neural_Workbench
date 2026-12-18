import torch
from torch import nn

EXAMPLE_INPUT = {"input": torch.zeros(2, 10)}


def build():
    return nn.Sequential(nn.Linear(10, 20), nn.Linear(30, 5))
