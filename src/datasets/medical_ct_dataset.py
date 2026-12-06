from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class MedicalCTDataset(Dataset):
    def __init__(
        self,
        split_csv: str | Path,
        clinical_features_csv: str | Path | None = None,
        require_clinical: bool = False,
    ) -> None:
        self.df = pd.read_csv(split_csv)
        if "label_index" not in self.df.columns:
            raise ValueError("Split CSV must include label_index")
        self.clinical = None
        if clinical_features_csv is not None and Path(clinical_features_csv).exists():
            clin = pd.read_csv(clinical_features_csv)
            self.clinical = clin.set_index("case_id")
        self.require_clinical = require_clinical

    def __len__(self) -> int:
        return len(self.df)

    @property
    def clinical_dim(self) -> int:
        if self.clinical is None:
            return 0
        return int(self.clinical.shape[1])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.df.iloc[index]
        image = np.load(row["processed_path"]).astype(np.float32)
        if image.ndim == 3:
            image = image[None, ...]
        label = int(row["label_index"])
        case_id = str(row["case_id"])

        if self.clinical is not None and case_id in self.clinical.index:
            clinical = self.clinical.loc[case_id].to_numpy(dtype=np.float32)
        elif self.require_clinical:
            raise ValueError(f"Clinical features missing for {case_id}")
        else:
            clinical = np.zeros((0,), dtype=np.float32)

        return {
            "image": torch.from_numpy(image),
            "clinical": torch.from_numpy(clinical),
            "label": torch.tensor(label, dtype=torch.long),
            "case_id": case_id,
        }
