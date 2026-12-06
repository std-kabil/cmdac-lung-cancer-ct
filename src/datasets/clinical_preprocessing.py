from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def preprocess_clinical_csv(
    clinical_csv: str | Path,
    output_csv: str | Path,
    id_column: str = "case_id",
) -> pd.DataFrame:
    df = pd.read_csv(clinical_csv)
    if id_column not in df.columns:
        raise ValueError(f"Clinical CSV must contain '{id_column}'")

    ids = df[[id_column]].copy()
    features = df.drop(columns=[id_column])
    numeric_cols = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in features.columns if c not in numeric_cols]

    parts = []
    if numeric_cols:
        numeric = features[numeric_cols].copy()
        numeric = numeric.fillna(numeric.median(numeric_only=True))
        scaled = MinMaxScaler().fit_transform(numeric)
        parts.append(pd.DataFrame(scaled, columns=numeric_cols))

    if categorical_cols:
        categorical = features[categorical_cols].fillna("missing").astype(str)
        parts.append(pd.get_dummies(categorical, columns=categorical_cols, dummy_na=False))

    if parts:
        out = pd.concat([ids] + parts, axis=1)
    else:
        out = ids

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out
