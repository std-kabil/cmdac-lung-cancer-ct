from __future__ import annotations

import torch
from torch import nn

from src.models.clinical_mlp import ClinicalEncoder
from src.models.resnet3d import ResNet3DEncoder


class SimpleFusionModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        clinical_dim: int,
        in_channels: int = 1,
        base_channels: int = 16,
        image_embedding_dim: int = 128,
        clinical_embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.image_encoder = ResNet3DEncoder(in_channels, base_channels, image_embedding_dim)
        self.clinical_encoder = ClinicalEncoder(clinical_dim, hidden_dim=clinical_embedding_dim, embedding_dim=clinical_embedding_dim)
        self.classifier = nn.Sequential(
            nn.Linear(image_embedding_dim + clinical_embedding_dim, image_embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(image_embedding_dim, num_classes),
        )

    def forward(self, image: torch.Tensor, clinical: torch.Tensor | None = None) -> torch.Tensor:
        if clinical is None or clinical.shape[1] == 0:
            raise ValueError("SimpleFusionModel requires clinical features.")
        image_embedding = self.image_encoder(image)
        clinical_embedding = self.clinical_encoder(clinical)
        return self.classifier(torch.cat([image_embedding, clinical_embedding], dim=1))
