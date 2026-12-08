from __future__ import annotations

import torch
from torch import nn
from torchvision import models

class ResNet18TLV3C(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            models.ResNet18_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )

        b = models.resnet18(weights=weights)

        self.conv1 = b.conv1
        self.bn1 = b.bn1
        self.relu = b.relu
        self.maxpool = b.maxpool

        self.layer1 = b.layer1
        self.layer2 = b.layer2
        self.layer3 = b.layer3
        self.layer4 = b.layer4

        self.avgpool = b.avgpool
        self.fc = nn.Linear(b.fc.in_features, 2)

    def forward(self, x):
        x = self.maxpool(
            self.relu(
                self.bn1(
                    self.conv1(x)
                )
            )
        )

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        return self.fc(x)

def configure_trainable(model, mode):
    for p in model.parameters():
        p.requires_grad = False

    if mode == "fc":
        modules = [model.fc]

    elif mode == "layer4":
        modules = [model.layer4, model.fc]

    elif mode == "layer3_4":
        modules = [model.layer3, model.layer4, model.fc]

    elif mode == "full":
        modules = [model]

    else:
        raise ValueError(mode)

    for module in modules:
        for p in module.parameters():
            p.requires_grad = True

def parameter_groups(model, mode):
    if mode == "fc":
        return [
            {
                "params": model.fc.parameters(),
                "lr": 1e-3,
            }
        ]

    if mode == "layer4":
        return [
            {
                "params": model.layer4.parameters(),
                "lr": 1e-4,
            },
            {
                "params": model.fc.parameters(),
                "lr": 3e-4,
            },
        ]

    if mode == "layer3_4":
        return [
            {
                "params": model.layer3.parameters(),
                "lr": 1e-5,
            },
            {
                "params": model.layer4.parameters(),
                "lr": 3e-5,
            },
            {
                "params": model.fc.parameters(),
                "lr": 1e-4,
            },
        ]

    if mode == "full":
        encoder = []
        head = []

        for name, p in model.named_parameters():
            if name.startswith("fc"):
                head.append(p)
            else:
                encoder.append(p)

        return [
            {
                "params": encoder,
                "lr": 1e-5,
            },
            {
                "params": head,
                "lr": 1e-4,
            },
        ]

    raise ValueError(mode)
