from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.proj = (
            nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.proj(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity, inplace=True)


class ResNet3DEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 16, embedding_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock3D(base_channels, base_channels, stride=1)
        self.layer2 = ResidualBlock3D(base_channels, base_channels * 2, stride=2)
        self.layer3 = ResidualBlock3D(base_channels * 2, base_channels * 4, stride=2)
        self.layer4 = ResidualBlock3D(base_channels * 4, base_channels * 8, stride=2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(base_channels * 8, embedding_dim)
        self.feature_channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f1, f2, f3, f4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        pooled = self.pool(features[-1]).flatten(1)
        return self.fc(pooled)


class ResNet3DClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        base_channels: int = 16,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = ResNet3DEncoder(in_channels, base_channels, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, image: torch.Tensor, clinical: torch.Tensor | None = None) -> torch.Tensor:
        return self.classifier(self.encoder(image))
