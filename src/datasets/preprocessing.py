from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import nibabel as nib
except Exception:  # pragma: no cover
    nib = None

try:
    import SimpleITK as sitk
except Exception:  # pragma: no cover
    sitk = None


def load_ct_volume(path: str | Path) -> tuple[np.ndarray, tuple[float, float, float] | None]:
    p = Path(path)
    if p.is_dir():
        if sitk is None:
            raise ImportError("SimpleITK is required to load DICOM folders.")
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(p))
        if not series_ids:
            raise ValueError(f"No DICOM series found in {p}")
        files = reader.GetGDCMSeriesFileNames(str(p), series_ids[0])
        reader.SetFileNames(files)
        image = reader.Execute()
        array = sitk.GetArrayFromImage(image).astype(np.float32)  # z, y, x
        spacing = tuple(float(v) for v in image.GetSpacing()[::-1])
        return array, spacing

    suffixes = "".join(p.suffixes)
    if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        if nib is None:
            raise ImportError("nibabel is required to load NIfTI files.")
        image = nib.load(str(p))
        array = np.asarray(image.get_fdata(), dtype=np.float32)
        array = np.transpose(array, (2, 1, 0))  # approximate z, y, x
        spacing = tuple(float(v) for v in image.header.get_zooms()[:3][::-1])
        return array, spacing

    if p.suffix == ".npy":
        return np.load(p).astype(np.float32), None

    if p.suffix == ".npz":
        data = np.load(p)
        key = "image" if "image" in data else data.files[0]
        return data[key].astype(np.float32), None

    raise ValueError(f"Unsupported CT format: {p}")


def resample_to_spacing(
    volume: np.ndarray,
    spacing: tuple[float, float, float] | None,
    target_spacing: tuple[float, float, float],
) -> np.ndarray:
    if spacing is None or sitk is None:
        return volume
    image = sitk.GetImageFromArray(volume.astype(np.float32))
    image.SetSpacing(tuple(float(v) for v in spacing[::-1]))
    original_size = np.array(image.GetSize(), dtype=np.int32)
    original_spacing = np.array(image.GetSpacing(), dtype=np.float32)
    target = np.array(target_spacing[::-1], dtype=np.float32)
    new_size = np.maximum(np.round(original_size * original_spacing / target).astype(int), 1)
    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetOutputSpacing(tuple(float(v) for v in target))
    resampler.SetSize([int(v) for v in new_size])
    resampled = resampler.Execute(image)
    return sitk.GetArrayFromImage(resampled).astype(np.float32)


def window_ct(volume: np.ndarray, level: float = -600, width: float = 1500) -> np.ndarray:
    low = level - width / 2.0
    high = level + width / 2.0
    return np.clip(volume, low, high)


def normalize_intensity(volume: np.ndarray) -> np.ndarray:
    volume = volume.astype(np.float32)
    mean = float(np.mean(volume))
    std = float(np.std(volume))
    if std < 1e-6:
        return volume - mean
    return (volume - mean) / std


def crop_with_box(volume: np.ndarray, box: dict[str, float], patch_size: tuple[int, int, int]) -> np.ndarray:
    center = (
        int(round((box["z_min"] + box["z_max"]) / 2.0)),
        int(round((box["y_min"] + box["y_max"]) / 2.0)),
        int(round((box["x_min"] + box["x_max"]) / 2.0)),
    )
    return crop_or_pad(volume, patch_size, center=center)


def scale_box_to_spacing(
    box: dict[str, float],
    spacing: tuple[float, float, float] | None,
    target_spacing: tuple[float, float, float],
) -> dict[str, float]:
    if spacing is None:
        return dict(box)
    z_scale = float(spacing[0]) / float(target_spacing[0])
    y_scale = float(spacing[1]) / float(target_spacing[1])
    x_scale = float(spacing[2]) / float(target_spacing[2])
    scaled = dict(box)
    scaled["z_min"] = float(box["z_min"]) * z_scale
    scaled["z_max"] = float(box["z_max"]) * z_scale
    scaled["y_min"] = float(box["y_min"]) * y_scale
    scaled["y_max"] = float(box["y_max"]) * y_scale
    scaled["x_min"] = float(box["x_min"]) * x_scale
    scaled["x_max"] = float(box["x_max"]) * x_scale
    return scaled


def crop_or_pad(
    volume: np.ndarray,
    patch_size: tuple[int, int, int],
    center: tuple[int, int, int] | None = None,
) -> np.ndarray:
    if center is None:
        center = tuple(int(s // 2) for s in volume.shape)

    slices_src = []
    slices_dst = []
    for dim, size, c in zip(volume.shape, patch_size, center):
        start = int(c - size // 2)
        end = start + size
        src_start = max(start, 0)
        src_end = min(end, dim)
        dst_start = max(0, -start)
        dst_end = dst_start + (src_end - src_start)
        slices_src.append(slice(src_start, src_end))
        slices_dst.append(slice(dst_start, dst_end))

    out = np.zeros(patch_size, dtype=np.float32)
    out[tuple(slices_dst)] = volume[tuple(slices_src)]
    return out


def preprocess_volume(
    image_path: str | Path,
    patch_size: tuple[int, int, int],
    window_level: float,
    window_width: float,
    apply_resampling: bool = True,
    resample_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    box: dict[str, float] | None = None,
) -> np.ndarray:
    volume, spacing = load_ct_volume(image_path)
    crop_box = box
    if apply_resampling:
        crop_box = scale_box_to_spacing(box, spacing, resample_spacing) if box is not None else None
        volume = resample_to_spacing(volume, spacing, resample_spacing)
    volume = window_ct(volume, window_level, window_width)
    if crop_box is not None:
        volume = crop_with_box(volume, crop_box, patch_size)
    else:
        volume = crop_or_pad(volume, patch_size)
    return normalize_intensity(volume).astype(np.float32)
