"""Paired-mask MAISI VAE parity against pinned Torch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from golden_fixtures import seed_torch
from medmlx_core.ops import as_fp32
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi

from mlx_generate_ctmr._arrays import as_numpy
from mlx_generate_ctmr.mask_decode import (
    sliding_window_decode_mask_labels_ncdhw,
    sliding_window_decode_mask_logits_ncdhw,
)

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime


def test_mask_labels_match_blended_logits_with_padding_and_overlap(mx: MlxRuntime) -> None:
    """A padded, overlapping grid must preserve every voxel's winning class and remap."""
    from mlx_generate_ctmr.mask_vae import PRODUCTION_MASK_VAE_CONSTRUCTOR

    seed_torch(23)
    module = AutoencoderKlMaisi(**PRODUCTION_MASK_VAE_CONSTRUCTOR).eval()
    weights = {name: as_fp32(value.numpy(), mx) for name, value in module.state_dict().items()}
    latent = as_fp32(torch.randn(1, 4, 5, 3, 6).numpy(), mx)
    lookup = np.arange(124, -1, -1, dtype=np.int32)
    roi = (3, 4, 4)
    logits = sliding_window_decode_mask_logits_ncdhw(latent, weights, roi=roi, mx=mx)
    labels = sliding_window_decode_mask_labels_ncdhw(
        latent, weights, roi=roi, label_id_map=lookup, mx=mx
    )
    expected = lookup[np.argmax(as_numpy(logits), axis=1, keepdims=True)]
    np.testing.assert_array_equal(as_numpy(labels), expected)
