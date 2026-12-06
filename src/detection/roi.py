from __future__ import annotations

import numpy as np

from src.datasets.preprocessing import crop_or_pad


def center_crop_roi(volume: np.ndarray, patch_size: tuple[int, int, int]) -> np.ndarray:
    return crop_or_pad(volume, patch_size)


def detection_status() -> str:
    return (
        "YOLO detection is not implemented in the default pipeline. "
        "When bounding boxes are unavailable, the project uses center-crop or annotation-based ROI extraction."
    )
