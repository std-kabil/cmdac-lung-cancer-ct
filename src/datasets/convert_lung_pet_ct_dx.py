from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import pydicom

try:
    import SimpleITK as sitk
except Exception:  # pragma: no cover
    sitk = None


RAW_DIR = Path("data/raw")
DATASET_DIR = RAW_DIR / "lung_pet_ct_dx"
IMAGES_DIR = DATASET_DIR / "images"
IMAGE_CASE_ROOT = IMAGES_DIR / "Lung-PET-CT-Dx"
METADATA_CSV = IMAGES_DIR / "metadata.csv"
ANNOTATION_ROOT = DATASET_DIR / "annotations" / "Annotation"
CLINICAL_XLSX = DATASET_DIR / "clinical" / "statistics-clinical-20201221.xlsx"

TCIA_URL = "https://www.cancerimagingarchive.net/collection/lung-pet-ct-dx/"

PREFIX_TO_LABEL = {
    "A": "adenocarcinoma",
    "B": "small_cell_carcinoma",
    "E": "large_or_squamous_cell_carcinoma",
    "G": "large_or_squamous_cell_carcinoma",
}

PREFIX_TO_SOURCE_DIAGNOSIS = {
    "A": "adenocarcinoma",
    "B": "small_cell_carcinoma",
    "E": "large_cell_carcinoma",
    "G": "squamous_cell_carcinoma",
}

CASE_ID_CORRECTIONS = {
    # TCIA version notes state that Subject Lung_Dx-A0266 belonged to Lung_Dx-A0251.
    "A0266": "A0251",
}

ANNOTATION_CASE_ALIASES = {
    "A0251": "A0266",
}

CLINICAL_FEATURE_COLUMNS = {
    "Sex": "sex",
    "Age": "age",
    "weight (kg)": "weight_kg",
    "T-Stage": "t_stage",
    "N-Stage": "n_stage",
    "Ｍ-Stage": "m_stage",
    "Histopathological grading": "histopathological_grading",
    "Smoking History": "smoking_history",
}

DIAGNOSTIC_TERMS = (
    "chest",
    "thorax",
    "thoraxroutine",
    "thorax routine",
    "lung",
    "lungc",
    "5mm",
    "standard",
    "stnd",
    "routine",
    "recon",
    "a phase",
    "b30f",
    "b31f",
    "b40f",
    "b70f",
)

NON_DIAGNOSTIC_TERMS = (
    "range",
    "wb",
    "whole body",
    "smart prep",
    "scout",
    "localizer",
    "topogram",
    "tmp",
    "rtd",
    "mip",
    "secondary",
)


@dataclass
class SeriesCandidate:
    case_id: str
    subject_id: str
    series_uid: str
    study_uid: str
    study_date: str
    study_description: str
    series_description: str
    modality: str
    number_of_images: int
    relative_image_path: Path
    absolute_image_path: Path
    diagnostic_score: int
    non_diagnostic_score: int
    is_diagnostic: bool
    annotation_matches: int = 0


def normalize_case_id(value: Any) -> str | None:
    text = str(value).strip()
    match = re.search(r"(?:Lung_Dx-)?([A-Za-z]\d{4})", text)
    if not match:
        return None
    case_id = match.group(1).upper()
    return CASE_ID_CORRECTIONS.get(case_id, case_id)


def label_from_case_id(case_id: str) -> str | None:
    return PREFIX_TO_LABEL.get(case_id[:1].upper())


def source_diagnosis_from_case_id(case_id: str) -> str | None:
    return PREFIX_TO_SOURCE_DIAGNOSIS.get(case_id[:1].upper())


def read_metadata(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "Series UID",
        "Subject ID",
        "Study UID",
        "Study Description",
        "Study Date",
        "Series Description",
        "Modality",
        "Number of Images",
        "File Location",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    return df


def clinical_label_column_note(df: pd.DataFrame) -> str:
    generated = {"case_id", "label", "source_diagnosis"}
    candidates = [
        c
        for c in df.columns
        if c not in generated
        and any(token in str(c).lower() for token in ("histology", "pathology", "diagnosis", "diagnostic"))
    ]
    if candidates:
        return ", ".join(str(c) for c in candidates)
    return "No explicit histology/pathology/diagnosis subtype column was present."


def read_clinical(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Clinical Data")
    if "NewPatientID" not in df.columns:
        raise ValueError("Clinical workbook does not contain the expected NewPatientID column.")
    df = df.copy()
    df["case_id"] = df["NewPatientID"].map(normalize_case_id)
    df["label"] = df["case_id"].map(lambda x: label_from_case_id(x) if isinstance(x, str) else None)
    df["source_diagnosis"] = df["case_id"].map(
        lambda x: source_diagnosis_from_case_id(x) if isinstance(x, str) else None
    )
    return df


def clean_clinical_features(clinical: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    selected = ["case_id"] + [c for c in CLINICAL_FEATURE_COLUMNS if c in clinical.columns]
    out = clinical[selected].copy()
    out = out.rename(columns=CLINICAL_FEATURE_COLUMNS)

    for column in out.columns:
        if column == "case_id":
            continue
        if pd.api.types.is_numeric_dtype(out[column]):
            median = out[column].median()
            out[column] = out[column].fillna(median)
        else:
            out[column] = out[column].astype("string").str.strip()
            out[column] = out[column].replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA})
            out[column] = out[column].fillna("unknown")

    feature_columns = [c for c in out.columns if c != "case_id"]
    return out, feature_columns


def case_folders(image_root: Path) -> list[Path]:
    return sorted(
        p
        for p in image_root.iterdir()
        if p.is_dir() and not p.is_symlink() and p.name.startswith("Lung_Dx-")
    )


def score_diagnostic(study_description: Any, series_description: Any, file_location: Any) -> tuple[int, int, bool]:
    text = " ".join(str(v).lower() for v in (study_description, series_description, file_location))
    diagnostic_score = sum(1 for token in DIAGNOSTIC_TERMS if token in text)
    non_diagnostic_score = sum(1 for token in NON_DIAGNOSTIC_TERMS if token in text)
    is_diagnostic = diagnostic_score > 0 and non_diagnostic_score == 0
    return diagnostic_score, non_diagnostic_score, is_diagnostic


def metadata_candidates(metadata: pd.DataFrame, raw_dir: Path) -> list[SeriesCandidate]:
    candidates: list[SeriesCandidate] = []
    ct = metadata[metadata["Modality"].astype(str).str.upper().eq("CT")].copy()
    for _, row in ct.iterrows():
        case_id = normalize_case_id(row["Subject ID"])
        if case_id is None:
            continue
        file_location = str(row["File Location"]).replace("\\", "/")
        file_location = file_location[2:] if file_location.startswith("./") else file_location
        relative_image_path = Path("lung_pet_ct_dx") / "images" / file_location
        absolute_image_path = raw_dir / relative_image_path
        diagnostic_score, non_diagnostic_score, is_diagnostic = score_diagnostic(
            row["Study Description"], row["Series Description"], file_location
        )
        candidates.append(
            SeriesCandidate(
                case_id=case_id,
                subject_id=str(row["Subject ID"]),
                series_uid=str(row["Series UID"]),
                study_uid=str(row["Study UID"]),
                study_date=str(row["Study Date"]),
                study_description=str(row["Study Description"]),
                series_description=str(row["Series Description"]),
                modality=str(row["Modality"]),
                number_of_images=int(row["Number of Images"]),
                relative_image_path=relative_image_path,
                absolute_image_path=absolute_image_path,
                diagnostic_score=diagnostic_score,
                non_diagnostic_score=non_diagnostic_score,
                is_diagnostic=is_diagnostic,
            )
        )
    return candidates


def annotation_uid_set(case_id: str, annotation_root: Path) -> set[str]:
    uids: set[str] = set()
    for annotation_case_id in {case_id, ANNOTATION_CASE_ALIASES.get(case_id, case_id)}:
        case_dir = annotation_root / annotation_case_id
        if case_dir.exists():
            uids.update(p.stem for p in case_dir.glob("*.xml"))
    return uids


def dicom_files(path: Path) -> list[Path]:
    files = sorted([p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".dcm"])
    if files:
        return files
    return sorted([p for p in path.rglob("*") if p.is_file()])


def ordered_dicom_files(path: Path) -> list[Path]:
    if sitk is not None:
        try:
            reader = sitk.ImageSeriesReader()
            series_ids = reader.GetGDCMSeriesIDs(str(path))
            if series_ids:
                return [Path(p) for p in reader.GetGDCMSeriesFileNames(str(path), series_ids[0])]
        except Exception:
            pass

    sortable: list[tuple[float, int, Path]] = []
    for index, file_path in enumerate(dicom_files(path)):
        try:
            ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=True)
            if "ImagePositionPatient" in ds and len(ds.ImagePositionPatient) >= 3:
                z_value = float(ds.ImagePositionPatient[2])
            else:
                z_value = float(getattr(ds, "InstanceNumber", index))
        except Exception:
            z_value = float(index)
        sortable.append((z_value, index, file_path))
    return [p for _, _, p in sorted(sortable)]


def series_sop_uids(path: Path) -> set[str]:
    uids: set[str] = set()
    for file_path in dicom_files(path):
        try:
            ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=True)
            uid = str(getattr(ds, "SOPInstanceUID", "")).strip()
            if uid:
                uids.add(uid)
        except Exception:
            continue
    return uids


def choose_series(
    candidates: list[SeriesCandidate],
    annotation_root: Path,
) -> dict[str, SeriesCandidate]:
    by_case: dict[str, list[SeriesCandidate]] = {}
    for candidate in candidates:
        if candidate.absolute_image_path.exists():
            by_case.setdefault(candidate.case_id, []).append(candidate)

    selected: dict[str, SeriesCandidate] = {}
    for case_id, case_candidates in by_case.items():
        best_diagnostic = max(int(c.is_diagnostic) for c in case_candidates)
        pool = [c for c in case_candidates if int(c.is_diagnostic) == best_diagnostic]
        max_images = max(c.number_of_images for c in pool)
        pool = [c for c in pool if c.number_of_images == max_images]

        if len(pool) > 1:
            annotation_uids = annotation_uid_set(case_id, annotation_root)
            if annotation_uids:
                for candidate in pool:
                    candidate.annotation_matches = len(series_sop_uids(candidate.absolute_image_path) & annotation_uids)

        pool = sorted(
            pool,
            key=lambda c: (
                c.annotation_matches,
                c.diagnostic_score,
                -c.non_diagnostic_score,
                c.study_date,
                c.series_uid,
            ),
            reverse=True,
        )
        selected[case_id] = pool[0]
    return selected


def parse_xml_boxes(xml_path: Path) -> list[dict[str, int]]:
    boxes: list[dict[str, int]] = []
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return boxes

    for obj in root.findall(".//object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        try:
            boxes.append(
                {
                    "x_min": int(float(box.findtext("xmin", ""))),
                    "x_max": int(float(box.findtext("xmax", ""))),
                    "y_min": int(float(box.findtext("ymin", ""))),
                    "y_max": int(float(box.findtext("ymax", ""))),
                }
            )
        except ValueError:
            continue
    return boxes


def sop_uid_to_z_index(series_path: Path) -> dict[str, int]:
    uid_to_z: dict[str, int] = {}
    for z_index, file_path in enumerate(ordered_dicom_files(series_path)):
        try:
            ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=True)
            uid = str(getattr(ds, "SOPInstanceUID", "")).strip()
            if uid:
                uid_to_z[uid] = z_index
        except Exception:
            continue
    return uid_to_z


def aggregate_case_box(case_id: str, series_path: Path, annotation_root: Path) -> dict[str, int] | None:
    annotation_case_ids = [case_id]
    alias = ANNOTATION_CASE_ALIASES.get(case_id)
    if alias is not None and alias not in annotation_case_ids:
        annotation_case_ids.append(alias)
    case_dirs = [annotation_root / annotation_case_id for annotation_case_id in annotation_case_ids]
    case_dirs = [case_dir for case_dir in case_dirs if case_dir.exists()]
    if not case_dirs:
        return None

    uid_to_z = sop_uid_to_z_index(series_path)
    aggregate: dict[str, int] | None = None
    for case_dir in case_dirs:
        for xml_path in sorted(case_dir.glob("*.xml")):
            z_index = uid_to_z.get(xml_path.stem)
            if z_index is None:
                continue
            for box in parse_xml_boxes(xml_path):
                current = {
                    "x_min": box["x_min"],
                    "x_max": box["x_max"],
                    "y_min": box["y_min"],
                    "y_max": box["y_max"],
                    "z_min": z_index,
                    "z_max": z_index,
                }
                if aggregate is None:
                    aggregate = current
                else:
                    for min_key in ("x_min", "y_min", "z_min"):
                        aggregate[min_key] = min(aggregate[min_key], current[min_key])
                    for max_key in ("x_max", "y_max", "z_max"):
                        aggregate[max_key] = max(aggregate[max_key], current[max_key])
    return aggregate


def write_class_distribution(labels: pd.DataFrame, output_csv: Path, output_png: Path) -> pd.DataFrame:
    class_names = sorted(labels["label"].unique().tolist())
    label_to_index = {label: i for i, label in enumerate(class_names)}
    counts = labels["label"].value_counts().reindex(class_names).fillna(0).astype(int)
    distribution = pd.DataFrame(
        {
            "label": class_names,
            "label_index": [label_to_index[label] for label in class_names],
            "count": [int(counts[label]) for label in class_names],
        }
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    distribution.to_csv(output_csv, index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(distribution["label"], distribution["count"], color=["#4C78A8", "#59A14F", "#E15759"])
    ax.set_title("Lung-PET-CT-Dx class distribution")
    ax.set_ylabel("Cases")
    ax.set_xlabel("Class")
    ax.tick_params(axis="x", rotation=15)
    for idx, count in enumerate(distribution["count"]):
        ax.text(idx, count + 1, str(count), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)
    return distribution


def build_outputs(args: argparse.Namespace) -> None:
    raw_dir = Path(args.raw_dir)
    dataset_dir = raw_dir / "lung_pet_ct_dx"
    image_root = dataset_dir / "images" / "Lung-PET-CT-Dx"
    metadata_csv = dataset_dir / "images" / "metadata.csv"
    annotation_root = dataset_dir / "annotations" / "Annotation"
    clinical_xlsx = dataset_dir / "clinical" / "statistics-clinical-20201221.xlsx"

    print("Inspecting Lung-PET-CT-Dx real dataset...")
    print(f"Image root: {image_root}")
    print(f"Metadata CSV: {metadata_csv}")
    print(f"Annotation root: {annotation_root}")
    print(f"Clinical XLSX: {clinical_xlsx}")

    clinical_raw = read_clinical(clinical_xlsx)
    clinical_features, feature_columns = clean_clinical_features(clinical_raw)
    metadata = read_metadata(metadata_csv)
    folders = case_folders(image_root)
    candidates = metadata_candidates(metadata, raw_dir)
    ct_series_count = len(candidates)
    selected = choose_series(candidates, annotation_root)

    label_rows = []
    selected_detail_rows = []
    for _, row in clinical_raw.sort_values("case_id").iterrows():
        case_id = row["case_id"]
        label = row["label"]
        if not isinstance(case_id, str) or not isinstance(label, str):
            continue
        candidate = selected.get(case_id)
        if candidate is None:
            continue
        label_rows.append(
            {
                "case_id": case_id,
                "image_path": candidate.relative_image_path.as_posix(),
                "label": label,
            }
        )
        selected_detail_rows.append(
            {
                "case_id": case_id,
                "source_diagnosis": source_diagnosis_from_case_id(case_id),
                "project_label": label,
                "series_description": candidate.series_description,
                "study_description": candidate.study_description,
                "number_of_images": candidate.number_of_images,
                "selected_as_diagnostic": candidate.is_diagnostic,
                "annotation_tie_matches": candidate.annotation_matches,
            }
        )

    labels = pd.DataFrame(label_rows).sort_values("case_id")
    labels.to_csv(raw_dir / "labels.csv", index=False)

    clinical_out = clinical_features[clinical_features["case_id"].isin(labels["case_id"])].sort_values("case_id")
    clinical_out.to_csv(raw_dir / "clinical.csv", index=False)

    selected_details = pd.DataFrame(selected_detail_rows).sort_values("case_id")
    tables_dir = Path("outputs/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    selected_details.to_csv(tables_dir / "selected_ct_series.csv", index=False)

    box_rows = []
    for _, row in labels.iterrows():
        series_path = raw_dir / row["image_path"]
        box = aggregate_case_box(str(row["case_id"]), series_path, annotation_root)
        if box is None:
            continue
        box_rows.append({"case_id": row["case_id"], **box})

    boxes = pd.DataFrame(box_rows)
    if not boxes.empty:
        boxes = boxes.sort_values("case_id")
        boxes.to_csv(raw_dir / "boxes.csv", index=False)
    else:
        boxes_path = raw_dir / "boxes.csv"
        if boxes_path.exists():
            boxes_path.unlink()

    missing_image_paths = int(sum(not (raw_dir / p).exists() for p in labels["image_path"]))
    cases_without_boxes = sorted(set(labels["case_id"]) - set(boxes["case_id"])) if not boxes.empty else labels["case_id"].tolist()

    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    class_distribution = write_class_distribution(
        labels,
        tables_dir / "class_distribution.csv",
        figures_dir / "class_distribution.png",
    )

    dataset_summary = pd.DataFrame(
        [
            {
                "dataset": "Lung-PET-CT-Dx",
                "num_clinical_rows": len(clinical_raw),
                "num_image_case_folders": len(folders),
                "num_ct_series_found": ct_series_count,
                "num_matched_cases": len(labels),
                "num_classes": labels["label"].nunique(),
                "num_missing_selected_ct_paths": missing_image_paths,
                "num_cases_with_boxes": len(boxes),
                "num_cases_without_boxes": len(cases_without_boxes),
                "clinical_available": True,
                "clinical_feature_count": len(feature_columns),
                "boxes_available": not boxes.empty,
                "demo": False,
                "label_source": "TCIA case ID prefix rule",
                "ct_selection_rule": "diagnostic-looking CT first, otherwise largest CT series",
            }
        ]
    )
    tables_dir.mkdir(parents=True, exist_ok=True)
    dataset_summary.to_csv(tables_dir / "dataset_summary.csv", index=False)

    print("")
    print("Conversion verification")
    print(f"- number of clinical rows read: {len(clinical_raw)}")
    print(f"- number of image case folders found: {len(folders)}")
    print(f"- number of CT series found: {ct_series_count}")
    print(f"- number of matched cases with labels: {len(labels)}")
    print(f"- number of missing selected CT image paths: {missing_image_paths}")
    print(f"- number of labels/classes: {labels['label'].nunique()}")
    print("- class distribution:")
    for _, row in class_distribution.iterrows():
        print(f"  - {row['label']}: {row['count']}")
    print(f"- number of cases with boxes: {len(boxes)}")
    if cases_without_boxes:
        print(f"- cases without parsed boxes: {', '.join(cases_without_boxes)}")
    print("- 5 example rows from labels.csv:")
    print(labels.head(5).to_string(index=False))
    print("- 5 example rows from clinical.csv:")
    print(clinical_out.head(5).to_string(index=False))
    if not boxes.empty:
        print("- 5 example rows from boxes.csv:")
        print(boxes.head(5).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Lung-PET-CT-Dx into project CSV manifests.")
    parser.add_argument("--raw-dir", default=str(RAW_DIR), help="Project raw data directory.")
    args = parser.parse_args()
    build_outputs(args)


if __name__ == "__main__":
    main()
