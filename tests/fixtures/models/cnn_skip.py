import torch
from torch import nn

EXAMPLE_INPUT = {"x": torch.zeros(2, 3, 16, 16)}


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 3, 1)
        )

    def forward(self, x):
        return x + self.branch(x)


def build():
    return Residual()
