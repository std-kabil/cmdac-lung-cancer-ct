from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from src.models.clinical_mlp import ClinicalEncoder
from src.models.resnet3d import ResNet3DEncoder


class CMHFBlock(nn.Module):
    def __init__(self, image_channels: int, clinical_dim: int, fusion_dim: int) -> None:
        super().__init__()
        self.image_proj = nn.Conv3d(image_channels, fusion_dim, kernel_size=1)
        self.clinical_query = nn.Linear(clinical_dim, fusion_dim)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, image_feature: torch.Tensor, clinical_feature: torch.Tensor) -> torch.Tensor:
        projected = self.image_proj(image_feature)
        b, c, d, h, w = projected.shape
        tokens = projected.flatten(2).transpose(1, 2)  # B, N, C
        query = self.clinical_query(clinical_feature).unsqueeze(1)  # B, 1, C
        scores = torch.matmul(query, tokens.transpose(1, 2)) / (c ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, tokens).transpose(1, 2).reshape(b, c, 1, 1, 1)
        fused = projected + self.alpha * context.expand_as(projected)
        return fused


class CMHFFusionModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        clinical_dim: int,
        in_channels: int = 1,
        base_channels: int = 16,
        fusion_dim: int = 128,
    ) -> None:
        super().__init__()
        self.image_encoder = ResNet3DEncoder(in_channels, base_channels, embedding_dim=fusion_dim)
        self.clinical_encoder = ClinicalEncoder(clinical_dim, hidden_dim=fusion_dim, embedding_dim=fusion_dim)
        self.blocks = nn.ModuleList(
            [CMHFBlock(ch, fusion_dim, fusion_dim) for ch in self.image_encoder.feature_channels]
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim * 5, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, image: torch.Tensor, clinical: torch.Tensor | None = None) -> torch.Tensor:
        if clinical is None or clinical.shape[1] == 0:
            raise ValueError("CMHF requires clinical features.")
        clinical_feature = self.clinical_encoder(clinical)
        image_features = self.image_encoder.forward_features(image)
        pooled = []
        for feature, block in zip(image_features, self.blocks):
            fused = block(feature, clinical_feature)
            pooled.append(F.adaptive_avg_pool3d(fused, 1).flatten(1))
        pooled.append(clinical_feature)
        return self.classifier(torch.cat(pooled, dim=1))
