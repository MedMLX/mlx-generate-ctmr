"""MAISI MLX VAE decode parity against recorded goldens and pinned Torch."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from golden_fixtures import load_boundary, mlx_weights, seed_torch
from medmlx_core.ops import as_fp32
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
from real_mask import real_ct_image
from tolerances import VAE_ATOL, VAE_RTOL

from mlx_generate_ctmr._arrays import FloatArray, as_numpy
from mlx_generate_ctmr.mask_vae import decode_mask_vae_ncdhw
from mlx_generate_ctmr.vae import decode_vae_ncdhw

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import VaeConstructor

torch_from_numpy = cast(Callable[[FloatArray], torch.Tensor], vars(torch)["from_numpy"])


def test_vae_decode_matches_torch_golden(mx: MlxRuntime) -> None:
    """Compare native VAE decode output with the Torch recording."""
    manifest, arrays = load_boundary("vae")
    z, weights = as_fp32(arrays["z"], mx), mlx_weights(arrays, mx)
    post_quant, decoded = decode_vae_ncdhw(z, weights, constructor=manifest["constructor"], mx=mx)
    for actual, key in ((post_quant, "post_quant"), (decoded, "decoded")):
        np.testing.assert_allclose(as_numpy(actual), arrays[key], rtol=VAE_RTOL, atol=VAE_ATOL)


@pytest.mark.parametrize("kind", ["ct", "mask"])
def test_vae_decode_matches_pinned_torch(mx: MlxRuntime, kind: str) -> None:
    """Decode a CT or mask latent from the source encoder and compare with the source."""
    constructor: VaeConstructor = {
        "spatial_dims": 3,
        "in_channels": 1,
        "out_channels": 1,
        "num_res_blocks": [1, 1, 1],
        "num_channels": [32, 32, 32],
        "attention_levels": [False, False, False],
        "latent_channels": 4,
        "norm_num_groups": 32,
        "norm_eps": 1e-6,
        "with_encoder_nonlocal_attn": False,
        "with_decoder_nonlocal_attn": False,
        "include_fc": False,
        "use_combined_linear": False,
        "use_flash_attention": False,
        "use_checkpointing": False,
        "use_convtranspose": False,
        "num_splits": 1,
        "dim_split": 1,
        "norm_float16": False,
        "print_info": False,
        "save_mem": False,
    }
    if kind == "mask":
        constructor.update(
            in_channels=8, out_channels=125, num_channels=[32, 64, 128],
            num_res_blocks=[1, 2, 2], use_convtranspose=True,
        )
    module = AutoencoderKlMaisi(**constructor).to("cpu").eval()
    seed_torch(23)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0.0, 0.02)
    image = torch.randn(1, 8, 16, 16, 16) if kind == "mask" else torch_from_numpy(real_ct_image(16))
    with torch.inference_mode():
        latent, _sigma = module.encode(image)
        expected = module.decode(latent)
    weights = {name: as_fp32(value.numpy(), mx) for name, value in module.state_dict().items()}
    decode = decode_mask_vae_ncdhw if kind == "mask" else decode_vae_ncdhw
    _post_quant, decoded = decode(
        as_fp32(latent.numpy(), mx), weights, constructor=constructor, mx=mx
    )
    np.testing.assert_allclose(as_numpy(decoded), expected.numpy(), rtol=VAE_RTOL, atol=VAE_ATOL)
