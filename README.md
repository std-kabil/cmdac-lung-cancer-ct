# CM-DAC: Multimodal Lung Cancer Subtyping in CT Scans

PyTorch implementation of a multimodal lung cancer histological subtyping pipeline inspired by *Clinical Prior Guided Cross-Modal Hierarchical Fusion for Histological Subtyping of Lung Cancer in CT Scans* (CM-DAC), evaluated on the public TCIA **Lung-PET-CT-Dx** dataset.

Full project report: [report.pdf](report.pdf)

The repository compares five models across CT volumes and structured clinical features:
- `resnet3d`: image-only 3D ResNet baseline
- `clinical_mlp`: tabular clinical metadata baseline
- `simple_fusion`: 3D image encoder + clinical MLP concatenation
- `cmhf`: multi-scale clinical-guided cross-modal attention fusion
- `contrastive`: CMHF backbone aligned with text-label prototypes

## Setup

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate cmdac-medimg
```

Or install Python dependencies directly with `pip`:

```bash
pip install -r requirements.txt
```

## Dataset Layout

Download **Lung-PET-CT-Dx** from TCIA and place the files under `data/raw/lung_pet_ct_dx/`:

```text
data/raw/lung_pet_ct_dx/
  images/
    Lung-PET-CT-Dx/
    metadata.csv
  annotations/
    Annotation/
  clinical/
    statistics-clinical-20201221.xlsx
```

Alternatively, you can supply your own dataset directly in `data/raw/`:
- `data/raw/labels.csv`: `case_id,image_path,label` (supports DICOM folders, `.nii`/`.nii.gz`, `.npy`, `.npz`)
- `data/raw/clinical.csv` (optional): `case_id` plus numeric/categorical clinical features
- `data/raw/boxes.csv` (optional): `case_id,x_min,x_max,y_min,y_max,z_min,z_max` (falls back to center crop if omitted)

## Usage

### 1. Convert Lung-PET-CT-Dx manifests

Selects one diagnostic CT series per case, maps subtypes (`adenocarcinoma`, `small_cell_carcinoma`, `large_or_squamous_cell_carcinoma`), cleans clinical features, and aggregates XML lesion bounding boxes into `data/raw/{labels,clinical,boxes}.csv`:

```bash
python -m src.datasets.convert_lung_pet_ct_dx
```

### 2. Preprocess CT volumes and create splits

Applies lung windowing (WL -600, WW 1500), isotropic resampling, ROI cropping, clinical feature encoding, and stratified train/val/test splits:

```bash
python -m src.datasets.prepare_data --config configs/data.yaml
```

Optional QC overlays and exploratory plots:

```bash
python -m src.datasets.qc_lung_pet_ct_dx
python -m src.analysis.generate_eda
```

### 3. Train models

```bash
python -m src.training.train --config configs/resnet3d.yaml
python -m src.training.train --config configs/clinical_mlp.yaml
python -m src.training.train --config configs/simple_fusion.yaml
python -m src.training.train --config configs/cmhf.yaml
python -m src.training.train --config configs/contrastive.yaml
```

Each training run writes its config, logs, best checkpoint, and learning curves to `outputs/runs/<model>_<timestamp>/`.

### 4. Evaluate

```bash
python -m src.evaluation.evaluate --config configs/eval.yaml --run-dir outputs/runs/<model>_<timestamp>
```

## Results (Lung-PET-CT-Dx, 355 cases)

Test set performance across the five models (full tables and figures are in `outputs/tables/`, `outputs/metrics/`, and `outputs/figures/`):

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cmhf` | 0.8148 | 0.7463 | 0.8140 | 0.7740 | 0.8876 |
| `contrastive` | 0.7593 | 0.5184 | 0.4579 | 0.4613 | 0.7784 |
| `clinical_mlp` | 0.7407 | 0.6333 | 0.6339 | 0.6203 | 0.8673 |
| `resnet3d` | 0.7407 | 0.4275 | 0.4491 | 0.4339 | 0.6568 |
| `simple_fusion` | 0.7222 | 0.6353 | 0.6275 | 0.6310 | 0.7899 |

## Project Structure

```text
configs/            YAML configs for preprocessing, models, and evaluation
src/
  analysis/         Exploratory data analysis plots and tables
  datasets/         Lung-PET-CT-Dx converter, CT preprocessing, splits, QC
  detection/        ROI crop utilities
  models/           3D ResNet, Clinical MLP, Simple Fusion, CMHF, Contrastive
  training/         Training loop, losses, CLI entrypoint
  evaluation/       Classification metrics, confusion matrices, plots
  utils/            Config I/O, logging, deterministic seeding
outputs/
  figures/          Training curves, confusion matrices, EDA and QC figures
  metrics/          Per-model JSON evaluation metrics
  tables/           CSV result summaries and dataset statistics
```
