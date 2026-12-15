"""Contrast CT and source-aligned labels for intensity QC cases."""

import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from medmlx_core.volumes import read_volume


def _env_volume_path(var_name: str) -> Path:
    """Resolve an external test volume path or skip cleanly when unconfigured."""
    raw = os.environ.get(var_name, "")
    path = Path(raw) if raw else None
    if path is None or not path.is_file():
        pytest.skip(f"Set {var_name} to a local test volume to run real-CT tests")
    return path


def ct_qc_case(case: str) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int16]]:
    """Load a CT crop in HU and map its liver and tumor masks to MAISI labels.

    The threshold case shifts the real CT intensities to place the liver median
    at 162 HU; the reject case shifts them beyond that bound. The NaN case
    removes liver samples to exercise the upstream missing-region behavior.
    """
    ct = read_volume(_env_volume_path("MEDMLX_TEST_CT"), role="ct", dtype=None)
    liver = read_volume(_env_volume_path("MEDMLX_TEST_MASK"), role="liver", dtype=None)
    tumor = read_volume(_env_volume_path("MEDMLX_TEST_TUMOR"), role="tumor", dtype=None)
    if any(
        image.data.shape != ct.data.shape or not np.allclose(image.affine, ct.affine)
        for image in (liver, tumor)
    ):
        raise ValueError("Contrast CT and mask grids must match")
    crop = (slice(100, 148), slice(210, 258), slice(45, 93))
    image = np.asarray(ct.data, dtype=np.float64)[crop].copy()
    liver_mask = np.asarray(liver.data, dtype=np.int16)[crop] > 0
    tumor_mask = np.asarray(tumor.data, dtype=np.int16)[crop] > 0
    labels = np.zeros(image.shape, dtype=np.int16)
    labels[liver_mask] = 1
    labels[tumor_mask] = 26
    if not np.any(labels == 1) or not np.any(labels == 26):
        raise ValueError("HCC-TACE crop must contain liver and tumor")
    if case == "reject":
        image += 500.0
    elif case == "boundary":
        image += 162.0 - float(np.median(image[labels == 1]))
    elif case == "nan":
        image[labels == 1] = np.nan
    elif case != "accept":
        raise ValueError(f"Unknown CT QC case: {case}")
    return image, labels
