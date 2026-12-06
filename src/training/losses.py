from __future__ import annotations

import torch
from torch import nn


def build_loss() -> nn.Module:
    return nn.CrossEntropyLoss()


def contrastive_loss(image_embeddings: torch.Tensor, text_embeddings: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = image_embeddings @ text_embeddings.t() / temperature
    labels = torch.arange(image_embeddings.shape[0], device=image_embeddings.device)
    return nn.CrossEntropyLoss()(logits, labels)
