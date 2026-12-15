"""Load a small contrast CT crop with its paired liver and tumor annotations."""

import os
from pathlib import Path

import numpy as np
import pytest
from medmlx_core.volumes import read_volume

from mlx_generate_ctmr._arrays import FloatArray, IntArray


def _env_volume_path(var_name: str) -> Path:
    """Resolve an external test volume path or skip cleanly when unconfigured."""
    raw = os.environ.get(var_name, "")
    path = Path(raw) if raw else None
    if path is None or not path.is_file():
        pytest.skip(f"Set {var_name} to a local test volume to run real-CT tests")
    return path


def real_ct_image(size: int) -> FloatArray:
    """Return a contrast CT cube in the MAISI encoder's clipped intensity units."""
    source = read_volume(_env_volume_path("MEDMLX_TEST_CT"), role="ct", dtype=None)
    crop = np.asarray(source.data, dtype=np.float32)[
        100:100 + size, 210:210 + size, 55:55 + size,
    ]
    if crop.shape != (size,) * 3:
        raise ValueError("The contrast CT does not cover the requested encoder cube")
    return np.clip(crop / np.float32(1000), -1, 1)[None, None].copy()


def real_liver_mask() -> IntArray:
    """Map real liver and lesion annotations into the MAISI label convention.

    A CT threshold supplies the required body envelope. Label 1 denotes liver,
    label 26 denotes liver tumor, and label 200 denotes other body tissue.
    """
    region = (slice(100, 116), slice(210, 226), slice(55, 71))
    ct_vol = read_volume(_env_volume_path("MEDMLX_TEST_CT"), role="ct", dtype=None)
    liver_vol = read_volume(_env_volume_path("MEDMLX_TEST_MASK"), role="liver", dtype=None)
    tumor_vol = read_volume(_env_volume_path("MEDMLX_TEST_TUMOR"), role="tumor", dtype=None)
    ct = np.asarray(ct_vol.data, dtype=np.float32)[region]
    liver = np.asarray(liver_vol.data, dtype=np.int16)[region] > 0
    tumor = np.asarray(tumor_vol.data, dtype=np.int16)[region] > 0
    labels = np.where(ct > -500, 200, 0).astype(np.int16)
    labels[liver] = 1
    labels[tumor] = 26
    return labels
