from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import shutil

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.medical_ct_dataset import MedicalCTDataset
from src.models.build_model import build_model, infer_clinical_dim
from src.training.trainer import Trainer
from src.utils.io import ensure_dir, load_yaml, resolve_path, save_yaml
from src.utils.seed import set_seed


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def update_shared_outputs(metrics: dict, model_name: str, run_dir: Path) -> None:
    ensure_dir("outputs/metrics")
    ensure_dir("outputs/figures")
    shutil.copy2(run_dir / "metrics.json", resolve_path(f"outputs/metrics/{model_name}_metrics.json"))
    shutil.copy2(run_dir / "training_curves.png", resolve_path(f"outputs/figures/training_curves_{model_name}.png"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    set_seed(int(config.get("seed", 42)))

    model_name = config["model"]["name"]
    output_dir = ensure_dir(config["outputs"]["output_dir"])
    run_dir = output_dir / "runs" / f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    splits_dir = resolve_path(config["data"]["splits_dir"])
    manifest_csv = resolve_path(config["data"]["manifest_csv"])
    if not manifest_csv.exists() or not (splits_dir / "train.csv").exists():
        raise FileNotFoundError("Prepared data not found. Run: python -m src.datasets.prepare_data --config configs/data.yaml")

    manifest = pd.read_csv(manifest_csv)
    resolved_demo = bool(manifest["demo"].any()) if "demo" in manifest.columns else False
    config["resolved_demo"] = resolved_demo
    clinical_csv = resolve_path(config["data"].get("clinical_features_csv", "data/processed/clinical_features.csv"))
    clinical_dim = infer_clinical_dim(config)
    requires_clinical = model_name in {"clinical_mlp", "simple_fusion", "cmhf", "contrastive"}
    if requires_clinical and clinical_dim <= 0:
        raise ValueError(f"{model_name} requires clinical features, but none were found.")

    train_ds = MedicalCTDataset(splits_dir / "train.csv", clinical_csv, require_clinical=requires_clinical)
    val_ds = MedicalCTDataset(splits_dir / "val.csv", clinical_csv, require_clinical=requires_clinical)
    test_ds = MedicalCTDataset(splits_dir / "test.csv", clinical_csv, require_clinical=requires_clinical)
    tr = config["training"]
    train_loader = DataLoader(train_ds, batch_size=int(tr["batch_size"]), shuffle=True, num_workers=int(tr["num_workers"]))
    val_loader = DataLoader(val_ds, batch_size=int(tr["batch_size"]), shuffle=False, num_workers=int(tr["num_workers"]))
    test_loader = DataLoader(test_ds, batch_size=int(tr["batch_size"]), shuffle=False, num_workers=int(tr["num_workers"]))

    model = build_model(config)
    save_yaml(config, run_dir / "config.yaml")
    device = get_device(tr.get("device", "auto"))
    trainer = Trainer(model, train_loader, val_loader, test_loader, config, run_dir, device)
    metrics = trainer.run()
    update_shared_outputs(metrics, model_name, run_dir)
    print(f"Training complete: {run_dir}")


if __name__ == "__main__":
    main()
