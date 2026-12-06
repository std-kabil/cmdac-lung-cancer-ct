from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.medical_ct_dataset import MedicalCTDataset
from src.evaluation.plots import plot_confusion_matrix, plot_results_bar
from src.models.build_model import build_model
from src.training.train import get_device
from src.training.trainer import predict
from src.utils.io import ensure_dir, load_yaml, resolve_path, save_json


def find_latest_run(output_dir: Path) -> Path:
    runs = sorted((output_dir / "runs").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not runs:
        raise FileNotFoundError("No run folders found under outputs/runs.")
    return runs[0]


def append_results(results_csv: Path, row: dict) -> None:
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if results_csv.exists():
        old = pd.read_csv(results_csv)
        if "demo" in old.columns:
            old_demo = old["demo"].astype(str).str.lower().isin(["true", "1", "yes"])
            old = old[old_demo] if bool(row["demo"]) else old[~old_demo]
        df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(subset=["model", "split", "demo"], keep="last")
    df.to_csv(results_csv, index=False)


def append_per_class(output_csv: Path, rows: pd.DataFrame, demo: bool) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = rows.copy()
    if output_csv.exists():
        old = pd.read_csv(output_csv)
        if "demo" in old.columns:
            old_demo = old["demo"].astype(str).str.lower().isin(["true", "1", "yes"])
            old = old[old_demo] if demo else old[~old_demo]
        else:
            old = old.iloc[0:0]
        df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(subset=["model", "split", "class_index", "demo"], keep="last")
    df.to_csv(output_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    eval_cfg = load_yaml(args.config)
    output_dir = resolve_path(eval_cfg["paths"]["output_dir"])
    if args.run_dir is not None:
        run_dir = resolve_path(args.run_dir)
    else:
        run_dir = find_latest_run(output_dir) if eval_cfg["paths"].get("run_dir") == "auto" else resolve_path(eval_cfg["paths"]["run_dir"])
    train_cfg = load_yaml(run_dir / "config.yaml")
    checkpoint_path = run_dir / "checkpoint_best.pt"

    device = get_device(eval_cfg["evaluation"].get("device", "auto"))
    model = build_model(train_cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    split = eval_cfg["data"].get("split", "test")
    split_csv = resolve_path(eval_cfg["data"]["splits_dir"]) / f"{split}.csv"
    clinical_csv = resolve_path(eval_cfg["data"].get("clinical_features_csv", "data/processed/clinical_features.csv"))
    requires_clinical = train_cfg["model"]["name"] in {"clinical_mlp", "simple_fusion", "cmhf", "contrastive"}
    dataset = MedicalCTDataset(split_csv, clinical_csv, require_clinical=requires_clinical)
    loader = DataLoader(
        dataset,
        batch_size=int(eval_cfg["evaluation"]["batch_size"]),
        shuffle=False,
        num_workers=int(eval_cfg["evaluation"]["num_workers"]),
    )
    y_true, y_pred, y_prob, loss = predict(model, loader, device, int(train_cfg["model"]["num_classes"]))
    from src.evaluation.metrics import compute_classification_metrics

    metrics = compute_classification_metrics(y_true, y_pred, y_prob, int(train_cfg["model"]["num_classes"]))
    metrics["loss"] = loss
    metrics["model"] = train_cfg["model"]["name"]
    metrics["run_dir"] = str(run_dir)
    metrics["split"] = split
    metrics["demo"] = bool(pd.read_csv(split_csv)["demo"].any()) if "demo" in pd.read_csv(split_csv).columns else False

    ensure_dir("outputs/tables")
    ensure_dir("outputs/figures")
    model_name = train_cfg["model"]["name"]
    save_json(metrics, f"outputs/metrics/{model_name}_{split}_evaluation.json")

    class_names = eval_cfg["evaluation"].get("class_names", [str(i) for i in range(int(train_cfg["model"]["num_classes"]))])
    class_names = class_names[: int(train_cfg["model"]["num_classes"])]
    cm_path = resolve_path(f"outputs/figures/confusion_matrix_{model_name}.png")
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        cm_path,
        f"Confusion matrix: {model_name}" + (" (demo)" if metrics["demo"] else ""),
    )

    per_class = pd.DataFrame(metrics["per_class"])
    per_class["model"] = model_name
    per_class["split"] = split
    per_class["demo"] = metrics["demo"]
    per_class["run_dir"] = str(run_dir)
    per_class["class_name"] = [class_names[i] if i < len(class_names) else str(i) for i in per_class["class_index"]]
    append_per_class(resolve_path("outputs/tables/per_class_metrics.csv"), per_class, bool(metrics["demo"]))

    result_row = {
        "model": model_name,
        "split": split,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "macro_auc": metrics["macro_auc"] if metrics["macro_auc"] is not None else "NA",
        "auc_note": metrics["auc_note"],
        "demo": metrics["demo"],
        "run_dir": str(run_dir),
    }
    results_csv = resolve_path(eval_cfg["paths"]["results_csv"])
    append_results(results_csv, result_row)
    plot_results_bar(results_csv, resolve_path("outputs/figures/results_comparison_bar_chart.png"))

    ablation_csv = resolve_path("outputs/tables/ablation.csv")
    pd.read_csv(results_csv).to_csv(ablation_csv, index=False)
    print(f"Evaluation complete: {results_csv}")


if __name__ == "__main__":
    main()
