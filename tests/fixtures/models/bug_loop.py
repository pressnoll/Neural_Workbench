import time

from torch import nn


class Stuck(nn.Module):
    def __init__(self):
        super().__init__()
        while True:
            time.sleep(1)


def build():
    return Stuck()
