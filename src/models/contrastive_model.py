from __future__ import annotations

import hashlib

import torch
from torch import nn
import torch.nn.functional as F

from src.models.cmhf import CMHFFusionModel


def hashed_text_embedding(text: str, dim: int) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=torch.float32)
    for token in text.lower().replace(".", "").replace(":", "").split():
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vec[idx] += sign
    return F.normalize(vec, dim=0)


class ContrastiveCMHFModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        clinical_dim: int,
        class_names: list[str],
        prompts: list[str],
        in_channels: int = 1,
        base_channels: int = 16,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        self.backbone = CMHFFusionModel(num_classes, clinical_dim, in_channels, base_channels, embedding_dim)
        self.image_projection = nn.Linear(num_classes, embedding_dim)
        prototypes = []
        for name in class_names:
            prompt_vectors = [hashed_text_embedding(p.format(class_name=name), embedding_dim) for p in prompts]
            prototypes.append(torch.stack(prompt_vectors).mean(dim=0))
        self.register_buffer("text_prototypes", F.normalize(torch.stack(prototypes), dim=1))

    def forward(self, image: torch.Tensor, clinical: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.backbone(image, clinical)
        embedding = F.normalize(self.image_projection(logits), dim=1)
        return torch.matmul(embedding, self.text_prototypes.t())
