"""Load a small HCC-TACE CT crop with its paired liver and tumor annotations."""

from pathlib import Path

import numpy as np
from medmlx_core.volumes import read_volume

from mlx_generate_ctmr._arrays import FloatArray, IntArray


def real_ct_image(size: int) -> FloatArray:
    """Return an HCC-TACE CT cube in the MAISI encoder's clipped intensity units."""
    root = Path.home() / ".cache/medmlx/test-data"
    source = read_volume(root / "hcc_063_ct.nii.gz", role="ct", dtype=None)
    crop = np.asarray(source.data, dtype=np.float32)[
        100:100 + size, 210:210 + size, 55:55 + size,
    ]
    if crop.shape != (size,) * 3:
        raise ValueError("The HCC-TACE CT does not cover the requested encoder cube")
    return np.clip(crop / np.float32(1000), -1, 1)[None, None].copy()


def real_liver_mask() -> IntArray:
    """Map real liver and lesion annotations into the MAISI label convention.

    A CT threshold supplies the required body envelope. Label 1 denotes liver,
    label 26 denotes liver tumor, and label 200 denotes other body tissue.
    """
    root = Path.home() / ".cache/medmlx/test-data"
    region = (slice(100, 116), slice(210, 226), slice(55, 71))
    ct_vol = read_volume(root / "hcc_063_ct.nii.gz", role="ct", dtype=None)
    liver_vol = read_volume(root / "hcc_063_liver.nii.gz", role="liver", dtype=None)
    tumor_vol = read_volume(root / "hcc_063_tumor.nii.gz", role="tumor", dtype=None)
    ct = np.asarray(ct_vol.data, dtype=np.float32)[region]
    liver = np.asarray(liver_vol.data, dtype=np.int16)[region] > 0
    tumor = np.asarray(tumor_vol.data, dtype=np.int16)[region] > 0
    labels = np.where(ct > -500, 200, 0).astype(np.int16)
    labels[liver] = 1
    labels[tumor] = 26
    return labels
