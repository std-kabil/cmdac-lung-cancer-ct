from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.plots import plot_training_curves
from src.training.losses import build_loss
from src.utils.io import save_json


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        "image": batch["image"].to(device),
        "clinical": batch["clinical"].to(device),
        "label": batch["label"].to(device),
        "case_id": batch["case_id"],
    }


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> tuple[list[int], list[int], np.ndarray, float]:
    model.eval()
    criterion = build_loss()
    y_true: list[int] = []
    y_pred: list[int] = []
    probs: list[np.ndarray] = []
    losses = []
    for batch in loader:
        batch = move_batch(batch, device)
        logits = model(batch["image"], batch["clinical"])
        loss = criterion(logits, batch["label"])
        prob = torch.softmax(logits, dim=1)
        losses.append(float(loss.item()))
        y_true.extend(batch["label"].cpu().numpy().tolist())
        y_pred.extend(torch.argmax(prob, dim=1).cpu().numpy().tolist())
        probs.append(prob.cpu().numpy())
    prob_array = np.concatenate(probs, axis=0) if probs else np.empty((0, num_classes))
    return y_true, y_pred, prob_array, float(np.mean(losses)) if losses else 0.0


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        config: dict,
        run_dir: Path,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.run_dir = run_dir
        self.device = device
        self.num_classes = int(config["model"]["num_classes"])
        tr = config["training"]
        self.criterion = build_loss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(tr["learning_rate"]),
            weight_decay=float(tr["weight_decay"]),
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", patience=2)
        self.patience = int(tr.get("early_stopping_patience", 5))

    def train_epoch(self) -> float:
        self.model.train()
        losses = []
        for batch in tqdm(self.train_loader, desc="train", leave=False):
            batch = move_batch(batch, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(batch["image"], batch["clinical"])
            loss = self.criterion(logits, batch["label"])
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def run(self) -> dict:
        log_path = self.run_dir / "train_log.csv"
        best_val = float("inf")
        bad_epochs = 0
        rows = []

        for epoch in range(1, int(self.config["training"]["epochs"]) + 1):
            train_loss = self.train_epoch()
            y_true, y_pred, y_prob, val_loss = predict(self.model, self.val_loader, self.device, self.num_classes)
            val_metrics = compute_classification_metrics(y_true, y_pred, y_prob, self.num_classes)
            self.scheduler.step(val_loss)
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
            rows.append(row)

            if val_loss < best_val:
                best_val = val_loss
                bad_epochs = 0
                torch.save(
                    {
                        "model_state_dict": self.model.state_dict(),
                        "config": self.config,
                        "epoch": epoch,
                        "best_val_loss": best_val,
                    },
                    self.run_dir / "checkpoint_best.pt",
                )
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        checkpoint = torch.load(self.run_dir / "checkpoint_best.pt", map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        y_true, y_pred, y_prob, test_loss = predict(self.model, self.test_loader, self.device, self.num_classes)
        metrics = compute_classification_metrics(y_true, y_pred, y_prob, self.num_classes)
        metrics["test_loss"] = test_loss
        metrics["model"] = self.config["model"]["name"]
        metrics["run_dir"] = str(self.run_dir)
        metrics["demo"] = bool(self.config.get("resolved_demo", False))
        save_json(metrics, self.run_dir / "metrics.json")
        plot_training_curves(log_path, self.run_dir / "training_curves.png", demo=bool(self.config.get("resolved_demo", False)))
        return metrics
