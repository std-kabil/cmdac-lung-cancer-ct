from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def create_splits(
    manifest: pd.DataFrame,
    splits_dir: str | Path,
    seed: int,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    stratify: bool = True,
) -> None:
    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    strat = manifest["label"] if stratify and manifest["label"].nunique() > 1 else None
    train_df, temp_df = train_test_split(
        manifest,
        train_size=train_fraction,
        random_state=seed,
        stratify=strat,
    )
    remaining = max(1e-8, 1.0 - train_fraction)
    val_ratio = val_fraction / remaining
    strat_temp = temp_df["label"] if stratify and temp_df["label"].nunique() > 1 and temp_df["label"].value_counts().min() > 1 else None
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_ratio,
        random_state=seed,
        stratify=strat_temp,
    )

    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)
