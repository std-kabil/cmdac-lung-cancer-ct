from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.datasets.convert_lung_pet_ct_dx import CLINICAL_XLSX, normalize_case_id


def save_missingness_table(clinical_xlsx: Path, output_csv: Path) -> pd.DataFrame:
    clinical = pd.read_excel(clinical_xlsx, sheet_name="Clinical Data")
    rows = []
    for column in clinical.columns:
        rows.append(
            {
                "column": column,
                "missing_count": int(clinical[column].isna().sum()),
                "missing_fraction": float(clinical[column].isna().mean()),
                "unique_values": int(clinical[column].nunique(dropna=True)),
            }
        )
    out = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out


def plot_age_by_class(labels: pd.DataFrame, clinical: pd.DataFrame, output_path: Path) -> None:
    merged = labels.merge(clinical[["case_id", "age"]], on="case_id", how="left")
    groups = [group["age"].dropna().to_numpy() for _, group in merged.groupby("label", sort=True)]
    labels_short = [
        label.replace("large_or_squamous_cell_carcinoma", "large/squamous").replace("_", " ")
        for label in sorted(merged["label"].unique())
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(groups, tick_labels=labels_short, showmeans=True)
    ax.set_ylabel("Age")
    ax.set_title("Age distribution by class")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_smoking_by_class(labels: pd.DataFrame, clinical: pd.DataFrame, output_path: Path) -> None:
    merged = labels.merge(clinical[["case_id", "smoking_history"]], on="case_id", how="left")
    counts = pd.crosstab(merged["label"], merged["smoking_history"]).sort_index()
    display_index = [
        idx.replace("large_or_squamous_cell_carcinoma", "large/squamous").replace("_", " ")
        for idx in counts.index
    ]
    counts.index = display_index
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot(kind="bar", stacked=True, ax=ax, color=["#4C78A8", "#F28E2B", "#59A14F", "#B07AA1"])
    ax.set_ylabel("Cases")
    ax.set_xlabel("Class")
    ax.set_title("Smoking history by class")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Smoking", loc="upper right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate real-data EDA tables and figures.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    outputs_dir = Path(args.outputs_dir)
    labels = pd.read_csv(raw_dir / "labels.csv")
    clinical = pd.read_csv(raw_dir / "clinical.csv")
    manifest = pd.read_csv("data/processed/manifest.csv")

    split_rows = []
    for split in ("train", "val", "test"):
        split_df = pd.read_csv(Path("data/splits") / f"{split}.csv")
        for label, count in split_df["label"].value_counts().sort_index().items():
            split_rows.append({"split": split, "label": label, "count": int(count)})
    pd.DataFrame(split_rows).to_csv(outputs_dir / "tables" / "split_distribution.csv", index=False)

    roi_counts = manifest["roi_mode"].value_counts().rename_axis("roi_mode").reset_index(name="count")
    roi_counts.to_csv(outputs_dir / "tables" / "roi_mode_distribution.csv", index=False)

    missingness = save_missingness_table(CLINICAL_XLSX, outputs_dir / "tables" / "clinical_source_missingness.csv")
    plot_age_by_class(labels, clinical, outputs_dir / "figures" / "age_by_class.png")
    plot_smoking_by_class(labels, clinical, outputs_dir / "figures" / "smoking_by_class.png")

    clinical_source = pd.read_excel(CLINICAL_XLSX, sheet_name="Clinical Data")
    clinical_source["case_id"] = clinical_source["NewPatientID"].map(normalize_case_id)
    clinical_source[["case_id", "NewPatientID", "Sex", "Age", "weight (kg)", "T-Stage", "N-Stage", "Ｍ-Stage", "Histopathological grading", "Smoking History"]].to_csv(
        outputs_dir / "tables" / "clinical_source_preview.csv",
        index=False,
    )

    print("EDA outputs generated.")


if __name__ == "__main__":
    main()
