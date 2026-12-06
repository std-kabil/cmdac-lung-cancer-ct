from __future__ import annotations

import torch
from torch import nn


class ClinicalEncoder(nn.Module):
    def __init__(self, clinical_dim: int, hidden_dim: int = 64, embedding_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(clinical_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, clinical: torch.Tensor) -> torch.Tensor:
        return self.net(clinical)


class ClinicalMLP(nn.Module):
    def __init__(
        self,
        clinical_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = ClinicalEncoder(clinical_dim, hidden_dim, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, image: torch.Tensor | None = None, clinical: torch.Tensor | None = None) -> torch.Tensor:
        if clinical is None or clinical.shape[1] == 0:
            raise ValueError("ClinicalMLP requires clinical features.")
        return self.classifier(self.encoder(clinical))
