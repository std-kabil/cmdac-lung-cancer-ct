from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch.nn as nn

from src.models.clinical_mlp import ClinicalMLP
from src.models.cmhf import CMHFFusionModel
from src.models.contrastive_model import ContrastiveCMHFModel
from src.models.resnet3d import ResNet3DClassifier
from src.models.simple_fusion import SimpleFusionModel
from src.utils.io import resolve_path


def infer_clinical_dim(config: dict) -> int:
    clinical_dim = config["model"].get("clinical_dim", 0)
    if clinical_dim != "auto":
        return int(clinical_dim)
    clinical_csv = resolve_path(config["data"].get("clinical_features_csv", "data/processed/clinical_features.csv"))
    if not clinical_csv.exists():
        return 0
    df = pd.read_csv(clinical_csv)
    return max(0, int(df.shape[1] - 1))


def build_model(config: dict) -> nn.Module:
    model_cfg = config["model"]
    name = model_cfg["name"]
    num_classes = int(model_cfg["num_classes"])
    clinical_dim = infer_clinical_dim(config)

    if name == "resnet3d":
        model = ResNet3DClassifier(
            num_classes=num_classes,
            in_channels=int(model_cfg.get("in_channels", 1)),
            base_channels=int(model_cfg.get("base_channels", 16)),
            embedding_dim=int(model_cfg.get("embedding_dim", 128)),
        )
    elif name == "clinical_mlp":
        if clinical_dim <= 0:
            raise ValueError("clinical_mlp requested but no clinical features are available.")
        model = ClinicalMLP(
            clinical_dim=clinical_dim,
            num_classes=num_classes,
            hidden_dim=int(model_cfg.get("hidden_dim", 64)),
            embedding_dim=int(model_cfg.get("embedding_dim", 128)),
        )
    elif name == "simple_fusion":
        if clinical_dim <= 0:
            raise ValueError("simple_fusion requested but no clinical features are available.")
        model = SimpleFusionModel(
            num_classes=num_classes,
            clinical_dim=clinical_dim,
            in_channels=int(model_cfg.get("in_channels", 1)),
            base_channels=int(model_cfg.get("base_channels", 16)),
            image_embedding_dim=int(model_cfg.get("image_embedding_dim", 128)),
            clinical_embedding_dim=int(model_cfg.get("clinical_embedding_dim", 64)),
        )
    elif name == "cmhf":
        if clinical_dim <= 0:
            raise ValueError("cmhf requested but no clinical features are available.")
        model = CMHFFusionModel(
            num_classes=num_classes,
            clinical_dim=clinical_dim,
            in_channels=int(model_cfg.get("in_channels", 1)),
            base_channels=int(model_cfg.get("base_channels", 16)),
            fusion_dim=int(model_cfg.get("fusion_dim", 128)),
        )
    elif name == "contrastive":
        if clinical_dim <= 0:
            raise ValueError("contrastive requested but no clinical features are available.")
        model = ContrastiveCMHFModel(
            num_classes=num_classes,
            clinical_dim=clinical_dim,
            class_names=model_cfg["class_names"],
            prompts=model_cfg["prompts"],
            in_channels=int(model_cfg.get("in_channels", 1)),
            base_channels=int(model_cfg.get("base_channels", 16)),
            embedding_dim=int(model_cfg.get("embedding_dim", 128)),
        )
    else:
        raise ValueError(f"Unknown model name: {name}")

    return model
