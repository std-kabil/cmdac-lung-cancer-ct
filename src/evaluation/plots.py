from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_training_curves(log_csv: str | Path, output_path: str | Path, demo: bool = False) -> None:
    df = pd.read_csv(log_csv)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["epoch"], df["train_loss"], label="train loss")
    if "val_loss" in df.columns:
        ax.plot(df["epoch"], df["val_loss"], label="val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training curves" + (" (demo)" if demo else ""))
    ax.legend()
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_confusion_matrix(cm: list[list[int]], class_names: list[str], output_path: str | Path, title: str) -> None:
    arr = np.asarray(cm)
    display_names = [
        str(name).replace("large_or_squamous_cell_carcinoma", "large/squamous").replace("_", " ")
        for name in class_names
    ]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(display_names)), display_names, rotation=35, ha="right")
    ax.set_yticks(range(len(display_names)), display_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_results_bar(results_csv: str | Path, output_path: str | Path) -> None:
    df = pd.read_csv(results_csv)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = df["model"].astype(str)
    x = np.arange(len(labels))
    width = 0.2
    for offset, metric in enumerate(["accuracy", "macro_precision", "macro_recall", "macro_f1"]):
        ax.bar(x + (offset - 1.5) * width, df[metric], width=width, label=metric)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison")
    ax.legend()
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
