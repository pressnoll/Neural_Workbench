"""Run with the preview wheel installed. Synthetic inputs, no dataset downloads."""
import shutil
from pathlib import Path

import torch
from torch import nn

import neuratrace as nt


class EchoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(32, 50)

    def forward(self, x):
        return self.classifier(self.encoder(x))


if __name__ == "__main__":
    torch.manual_seed(42)
    model = EchoNet()
    batches = [(torch.randn(8, 1, 32, 64), torch.randint(10, (8,))) for _ in range(4)]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.classifier = nn.Linear(32, 10)
    for label in ("Before", "After"):
        if label == "After":
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        report = nt.profile(model, batches, nn.CrossEntropyLoss(), optimizer,
                            dry_run=True, browser=True, delivery="snapshot")
        assert report.status == ("error" if label == "Before" else "ok")
        shutil.copyfile(report.viewer_path, Path(f"EchoNet-{label}.html"))
        print(label, [batch.loss for batch in report.profiles])
