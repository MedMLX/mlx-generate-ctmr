"""Sliding-window VAE decode blending parity with MONAI."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from _torch import from_numpy
from medmlx_core.ops import as_fp32
from monai.inferers.inferer import SlidingWindowInferer

from mlx_generate_ctmr._arrays import as_numpy
from mlx_generate_ctmr.decode import (
    DEFAULT_OVERLAP,
    Z_SCALE,
    sliding_window_ncdhw,
)
from mlx_generate_ctmr.maisi_mlx_feasibility import VAE_ATOL, VAE_RTOL

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array

def _nearest_x4(latent: Array, mx: MlxRuntime) -> Array:
    """Produce a simple nearest-neighbor 4x decoded window."""
    image = mx.mean(latent, axis=1, keepdims=True)
    for axis in (2, 3, 4):
        image = mx.repeat(image, Z_SCALE, axis=axis)
    return image


def _ramp_latent(spatial: tuple[int, int, int], mx: MlxRuntime) -> Array:
    """Build a deterministic native latent ramp."""
    axes = [np.arange(size, dtype=np.float32) * scale
            for size, scale in zip(spatial, (1.0, 0.1, 0.01), strict=True)]
    ramp = axes[0][:, None, None] + axes[1][None, :, None] + axes[2][None, None, :]
    return as_fp32(np.broadcast_to(ramp, (1, 4, *spatial)).copy(), mx)


class _TorchDecoder(torch.nn.Module):
    def __init__(self, window_dependent: bool) -> None:
        """Mirror the native fixture decoder in Torch."""
        super().__init__()
        self.window_dependent = window_dependent

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        """Average channels, optionally add the window mean, and upsample 4x."""
        image = window.mean(dim=1, keepdim=True)
        if self.window_dependent:
            image = image + window.mean()
        return torch.nn.functional.interpolate(image, scale_factor=Z_SCALE, mode="nearest-exact")


@pytest.mark.parametrize("window_dependent", [False, True])
@pytest.mark.parametrize(("spatial", "roi", "overlap"), [
    ((8, 8, 8), (6, 6, 6), DEFAULT_OVERLAP),
    ((3, 7, 5), (4, 4, 6), 0.5),
    ((4, 8, 4), (4, 4, 4), 0.0),
    ((7, 7, 7), (4, 4, 4), 0.0),
])
def test_window_blending_matches_pinned_monai(
    mx: MlxRuntime, window_dependent: bool, spatial: tuple[int, int, int],
    roi: tuple[int, int, int], overlap: float,
) -> None:
    """Compare overlapping Gaussian blending with MONAI's SlidingWindowInferer."""
    latent = _ramp_latent(spatial, mx)

    def predict(window: Array) -> Array:
        """Decode one window like the Torch fixture decoder."""
        image = _nearest_x4(window, mx)
        return image + mx.mean(window) if window_dependent else image

    tiled = sliding_window_ncdhw(latent, predict, mx=mx, roi=roi, overlap=overlap)
    actual = as_numpy(tiled)
    inferer = SlidingWindowInferer(
        roi_size=list(roi),
        sw_batch_size=1,
        overlap=overlap,
        mode="gaussian",
        sigma_scale=0.125,
        progress=False,
    )
    with torch.inference_mode():
        expected = cast(
            torch.Tensor, inferer(from_numpy(as_numpy(latent)), _TorchDecoder(window_dependent))
        )
    np.testing.assert_allclose(actual, expected.numpy(), rtol=VAE_RTOL, atol=VAE_ATOL)
    if not window_dependent:
        untiled = as_numpy(_nearest_x4(latent, mx))
        np.testing.assert_allclose(actual, untiled, rtol=VAE_RTOL, atol=VAE_ATOL)
