"""Paired-mask MAISI autoencoder constants."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlx_generate_ctmr._types import VaeConstructor

MASK_LOGIT_CHANNELS = 125

# Full-size topology of the released mask autoencoder, from config_network_rflow.json.
# Keep group norm in fp32 and leave checkpointing off.
PRODUCTION_MASK_VAE_CONSTRUCTOR: VaeConstructor = {
    "spatial_dims": 3,
    "in_channels": 8,
    "out_channels": 125,
    "latent_channels": 4,
    "num_channels": [32, 64, 128],
    "num_res_blocks": [1, 2, 2],
    "norm_num_groups": 32,
    "norm_eps": 1e-6,
    "attention_levels": [False, False, False],
    "with_encoder_nonlocal_attn": False,
    "with_decoder_nonlocal_attn": False,
    "use_flash_attention": False,
    "use_checkpointing": False,
    "use_convtranspose": True,
    "norm_float16": False,
    "num_splits": 4,
    "dim_split": 1,
    "print_info": False,
    "save_mem": False,
}
