"""Compare a missing classifier with a complete optimizer on synthetic images."""

import torch
from grain_net import build
from torch import nn

import neuratrace as nt


def main():
    torch.manual_seed(42)
    model = build()
    images = torch.randn(6, 3, 64, 64)
    labels = torch.tensor([0, 1, 2, 3, 1, 2])
    features = [
        p for name, p in model.named_parameters() if not name.startswith("classifier.")
    ]
    for parameters in (features, model.parameters()):
        optimizer = torch.optim.Adam(parameters, lr=0.001)
        report = nt.validate(
            model, images, labels, nn.CrossEntropyLoss(), optimizer, dry_run=True
        )
        print(report.status, report.viewer_path)
        for check in report.checks:
            print(check.stage, check.status, check.message)


if __name__ == "__main__":
    main()
