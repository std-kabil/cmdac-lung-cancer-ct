from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.datasets.clinical_preprocessing import preprocess_clinical_csv
from src.datasets.preprocessing import preprocess_volume
from src.datasets.splits import create_splits
from src.utils.io import ensure_dir, load_yaml, resolve_path
from src.utils.seed import set_seed


def has_real_data(raw_dir: Path, labels_csv: Path) -> bool:
    if not labels_csv.exists() or not any(raw_dir.rglob("*")):
        return False
    try:
        labels = pd.read_csv(labels_csv)
    except Exception:
        return False
    if "case_id" in labels.columns and labels["case_id"].astype(str).str.startswith("demo_").all():
        return False
    return True


def generate_demo_dataset(cfg: dict) -> pd.DataFrame:
    demo_cfg = cfg["demo"]
    raw_dir = ensure_dir(cfg["paths"]["raw_dir"])
    image_dir = ensure_dir(raw_dir / "demo_images")
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    rows = []
    clinical_rows = []
    class_names = demo_cfg["class_names"]
    patch_size = tuple(demo_cfg["patch_size"])

    for i in range(int(demo_cfg["num_samples"])):
        label_index = i % int(demo_cfg["num_classes"])
        label = class_names[label_index]
        volume = rng.normal(0, 0.15, size=patch_size).astype(np.float32)
        zz, yy, xx = np.indices(patch_size)
        center = np.array(patch_size) / 2 + rng.normal(0, 2, size=3)
        radius = 4 + label_index * 2
        lesion = ((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) < radius**2
        volume[lesion] += 1.0 + 0.25 * label_index
        case_id = f"demo_{i:03d}"
        image_path = image_dir / f"{case_id}.npy"
        np.save(image_path, volume)
        rows.append({"case_id": case_id, "image_path": str(image_path.relative_to(raw_dir)), "label": label})
        clinical_rows.append(
            {
                "case_id": case_id,
                "age": 45 + label_index * 10 + int(rng.integers(0, 5)),
                "sex": "female" if i % 2 else "male",
                "density": ["solid", "part-solid", "ground-glass"][label_index],
                "margin_score": float(label_index) + float(rng.random()),
            }
        )

    labels = pd.DataFrame(rows)
    labels.to_csv(raw_dir / "labels.csv", index=False)
    pd.DataFrame(clinical_rows).to_csv(raw_dir / "clinical.csv", index=False)
    return labels


def load_real_labels(labels_csv: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_csv)
    required = {"case_id", "image_path", "label"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"labels.csv missing columns: {sorted(missing)}")
    return labels


def load_boxes(boxes_csv: Path) -> dict[str, dict[str, float]]:
    if not boxes_csv.exists():
        return {}
    df = pd.read_csv(boxes_csv)
    required = {"case_id", "x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"boxes.csv missing columns: {sorted(missing)}")
    return {str(r["case_id"]): {k: float(r[k]) for k in required if k != "case_id"} for _, r in df.iterrows()}


def plot_class_distribution(df: pd.DataFrame, output_path: Path, demo: bool) -> None:
    counts = df["label"].value_counts().sort_index()
    counts.index = [
        str(label).replace("large_or_squamous_cell_carcinoma", "large/squamous").replace("_", " ")
        for label in counts.index
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="bar", ax=ax, color="#4C78A8")
    ax.set_ylabel("Cases")
    ax.set_title("Class distribution" + (" (demo)" if demo else ""))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_sample_slices(manifest: pd.DataFrame, output_path: Path, demo: bool) -> None:
    per_class = max(1, int(np.ceil(6 / max(1, manifest["label"].nunique()))))
    sample = manifest.sort_values(["label", "case_id"]).groupby("label", group_keys=False).head(per_class).head(6)
    if sample.empty:
        return
    fig, axes = plt.subplots(1, len(sample), figsize=(3 * len(sample), 3))
    if len(sample) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, sample.iterrows()):
        vol = np.load(row["processed_path"])
        z = int(np.argmax(np.std(vol, axis=(1, 2))))
        image = vol[z]
        vmin, vmax = np.percentile(image, [2, 98])
        if abs(float(vmax) - float(vmin)) < 1e-6:
            vmin, vmax = float(image.min()), float(image.max())
        ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
        label = str(row["label"]).replace("large_or_squamous_cell_carcinoma", "large/squamous")
        label = label.replace("_", " ")
        ax.set_title(f"{row['case_id']}\\n{label}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Sample preprocessed ROI slices" + (" (demo)" if demo else ""))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    set_seed(int(cfg.get("seed", 42)))

    paths = cfg["paths"]
    raw_dir = ensure_dir(paths["raw_dir"])
    processed_dir = ensure_dir(paths["processed_dir"])
    splits_dir = ensure_dir(paths["splits_dir"])
    ensure_dir("outputs/tables")
    ensure_dir("outputs/figures")

    labels_csv = resolve_path(paths["labels_csv"])
    boxes_csv = resolve_path(paths["boxes_csv"])
    clinical_csv = resolve_path(paths["clinical_csv"])
    demo_flag = cfg.get("demo_mode", "auto")
    demo = demo_flag is True or (demo_flag == "auto" and not has_real_data(raw_dir, labels_csv))

    if demo:
        labels = generate_demo_dataset(cfg)
        note = "Synthetic demo dataset generated because no real labels/images were found."
    else:
        labels = load_real_labels(labels_csv)
        note = "Real dataset labels found. Demo mode is disabled."

    boxes = load_boxes(boxes_csv)
    class_names = sorted(labels["label"].astype(str).unique().tolist())
    label_to_index = {label: i for i, label in enumerate(class_names)}

    patch_size = tuple(int(v) for v in cfg["preprocessing"]["patch_size"])
    manifest_rows = []
    for _, row in tqdm(labels.iterrows(), total=len(labels), desc="Preprocessing CT"):
        case_id = str(row["case_id"])
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = raw_dir / image_path
        box = boxes.get(case_id)
        patch = preprocess_volume(
            image_path,
            patch_size=patch_size,
            window_level=float(cfg["preprocessing"]["window_level"]),
            window_width=float(cfg["preprocessing"]["window_width"]),
            apply_resampling=bool(cfg["preprocessing"]["apply_resampling"]),
            resample_spacing=tuple(float(v) for v in cfg["preprocessing"]["resample_spacing"]),
            box=box,
        )
        out_path = processed_dir / f"{case_id}.npy"
        np.save(out_path, patch.astype(cfg["preprocessing"].get("save_dtype", "float32")))
        manifest_rows.append(
            {
                "case_id": case_id,
                "processed_path": str(out_path),
                "label": str(row["label"]),
                "label_index": label_to_index[str(row["label"])],
                "source_image_path": str(image_path),
                "roi_mode": "box" if box is not None else "center_crop",
                "demo": bool(demo),
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = resolve_path(paths["manifest_csv"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    create_splits(
        manifest,
        splits_dir,
        seed=int(cfg.get("seed", 42)),
        train_fraction=float(cfg["splits"]["train_fraction"]),
        val_fraction=float(cfg["splits"]["val_fraction"]),
        stratify=bool(cfg["splits"]["stratify"]),
    )
    split_counts = []
    for split_name in ("train", "val", "test"):
        split_df = pd.read_csv(splits_dir / f"{split_name}.csv")
        for label, count in split_df["label"].value_counts().sort_index().items():
            split_counts.append({"split": split_name, "label": label, "count": int(count)})
    split_summary = pd.DataFrame(split_counts)

    clinical_out = resolve_path("data/processed/clinical_features.csv")
    clinical_status = "No clinical CSV found."
    if clinical_csv.exists():
        clin = preprocess_clinical_csv(clinical_csv, clinical_out, id_column=cfg["data"]["clinical_id_column"])
        clinical_status = f"Clinical features saved with {max(0, clin.shape[1] - 1)} feature columns."

    dataset_summary = manifest.groupby(["label", "label_index"]).size().reset_index(name="count")
    dataset_summary.to_csv(resolve_path("outputs/tables/class_distribution.csv"), index=False)
    cases_with_boxes = int((manifest["roi_mode"] == "box").sum())
    center_crop_cases = sorted(manifest.loc[manifest["roi_mode"] == "center_crop", "case_id"].astype(str).tolist())
    pd.DataFrame(
        [
            {
                "num_cases": len(manifest),
                "num_classes": len(class_names),
                "demo": bool(demo),
                "roi_modes": ", ".join(sorted(manifest["roi_mode"].unique())),
                "num_cases_with_boxes": cases_with_boxes,
                "num_center_crop_fallback": len(center_crop_cases),
                "clinical_available": clinical_csv.exists(),
            }
        ]
    ).to_csv(resolve_path("outputs/tables/dataset_summary.csv"), index=False)

    plot_class_distribution(manifest, resolve_path("outputs/figures/class_distribution.png"), demo)
    plot_sample_slices(manifest, resolve_path("outputs/figures/sample_ct_slices.png"), demo)
    print(f"Prepared {len(manifest)} cases ({clinical_status})")


if __name__ == "__main__":
    main()
