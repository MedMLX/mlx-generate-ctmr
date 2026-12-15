"""Sliding-window VAE decode blending parity with MONAI."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from _torch import from_numpy
from medmlx_core.ops import as_fp32
from monai.inferers.inferer import SlidingWindowInferer

from mlx_generate_ctmr import decode
from mlx_generate_ctmr._arrays import as_numpy
from mlx_generate_ctmr.decode import (
    DEFAULT_OVERLAP,
    Z_SCALE,
    sliding_window_ncdhw,
)
from mlx_generate_ctmr.maisi_mlx_feasibility import VAE_ATOL, VAE_RTOL
from mlx_generate_ctmr.maisi_mlx_from_mask import PRODUCTION_VAE_CONSTRUCTOR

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


@pytest.mark.parametrize("spatial", [(2, 2, 5), (5, 5, 5)])
def test_decode_tiles_like_nv_generate_dynamic_infer(
    mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch, spatial: tuple[int, int, int]
) -> None:
    """Decode in one pass when the latent has no more voxels than the window.

    NV-Generate's ``dynamic_infer`` compares voxel counts: a (2, 2, 5) latent
    decodes in one pass against a (4, 4, 4) window although its last axis is
    longer, and a (5, 5, 5) latent is tiled with the window clamped to it.
    """
    roi = (4, 4, 4)
    latent = _ramp_latent(spatial, mx)

    def window_dependent_vae(
        window: Array, *_args: object, **_kwargs: object
    ) -> tuple[Array, Array]:
        """Decode like the window-dependent Torch fixture decoder."""
        return window, _nearest_x4(window, mx) + mx.mean(window)

    monkeypatch.setattr(decode, "decode_vae_ncdhw", window_dependent_vae)
    actual = as_numpy(
        decode.sliding_window_decode_ncdhw(
            latent, {}, constructor=PRODUCTION_VAE_CONSTRUCTOR, mx=mx, roi=roi
        )
    )
    images = from_numpy(as_numpy(latent))
    network = _TorchDecoder(window_dependent=True)
    with torch.inference_mode():
        if images[0:1, 0:1].numel() <= math.prod(roi):
            expected = cast(torch.Tensor, network(images))
        else:
            inferer = SlidingWindowInferer(
                roi_size=[min(window, size) for window, size in zip(roi, spatial, strict=True)],
                sw_batch_size=1,
                overlap=DEFAULT_OVERLAP,
                mode="gaussian",
                sigma_scale=0.125,
                progress=False,
            )
            expected = cast(torch.Tensor, inferer(images, network))
    np.testing.assert_allclose(actual, expected.numpy(), rtol=VAE_RTOL, atol=VAE_ATOL)
