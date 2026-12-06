from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom

from src.datasets.convert_lung_pet_ct_dx import ordered_dicom_files


RAW_DIR = Path("data/raw")


def window_for_display(image: np.ndarray, level: float = -600.0, width: float = 1500.0) -> np.ndarray:
    low = level - width / 2.0
    high = level + width / 2.0
    clipped = np.clip(image.astype(np.float32), low, high)
    return (clipped - low) / max(high - low, 1e-6)


def read_dicom_slice(path: Path) -> np.ndarray:
    ds = pydicom.dcmread(str(path), force=True)
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return arr * slope + intercept


def select_examples(labels: pd.DataFrame, boxes: pd.DataFrame, max_cases: int) -> pd.DataFrame:
    merged = labels.merge(boxes, on="case_id", how="inner")
    if merged.empty:
        return merged
    per_class = max(1, int(np.ceil(max_cases / max(1, merged["label"].nunique()))))
    examples = merged.sort_values(["label", "case_id"]).groupby("label", group_keys=False).head(per_class)
    return examples.head(max_cases)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create raw CT slice QC overlays for Lung-PET-CT-Dx boxes.")
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    parser.add_argument("--num-cases", type=int, default=9)
    parser.add_argument("--output", default="outputs/figures/qc_box_overlays.png")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    labels = pd.read_csv(raw_dir / "labels.csv")
    boxes_path = raw_dir / "boxes.csv"
    if not boxes_path.exists():
        raise FileNotFoundError("boxes.csv was not found; no box overlay QC figure can be made.")
    boxes = pd.read_csv(boxes_path)
    examples = select_examples(labels, boxes, args.num_cases)
    if examples.empty:
        raise ValueError("No cases with boxes were available for QC overlays.")

    cols = min(3, len(examples))
    rows = int(np.ceil(len(examples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows))
    axes_arr = np.atleast_1d(axes).reshape(rows, cols)
    used_rows = []

    for ax, (_, row) in zip(axes_arr.ravel(), examples.iterrows()):
        case_id = str(row["case_id"])
        series_path = raw_dir / str(row["image_path"])
        files = ordered_dicom_files(series_path)
        z_index = int(round((float(row["z_min"]) + float(row["z_max"])) / 2.0))
        z_index = max(0, min(z_index, len(files) - 1))
        image = read_dicom_slice(files[z_index])
        ax.imshow(window_for_display(image), cmap="gray", vmin=0, vmax=1)
        x_min = float(row["x_min"])
        y_min = float(row["y_min"])
        width = float(row["x_max"]) - x_min
        height = float(row["y_max"]) - y_min
        rect = patches.Rectangle((x_min, y_min), width, height, fill=False, edgecolor="#E15759", linewidth=2)
        ax.add_patch(rect)
        ax.set_title(f"{case_id} | {row['label']} | z={z_index}", fontsize=9)
        ax.axis("off")
        used_rows.append({"case_id": case_id, "label": row["label"], "z_index": z_index, "series_path": str(series_path)})

    for ax in axes_arr.ravel()[len(examples) :]:
        ax.axis("off")

    fig.suptitle("Raw CT annotation QC overlays", fontsize=12)
    fig.tight_layout()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    tables_dir = Path("outputs/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(used_rows).to_csv(tables_dir / "qc_box_overlay_examples.csv", index=False)
    print(f"QC figure saved to {output_path}")


if __name__ == "__main__":
    main()
