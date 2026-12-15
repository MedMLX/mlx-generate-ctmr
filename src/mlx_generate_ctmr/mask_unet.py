"""MLX port of the paired-mask conditioned ``DiffusionModelUNet``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array, HostArray, MaskUnetConstructor, ResidualArithmetic

from collections.abc import Mapping
from dataclasses import dataclass

from medmlx_core import ops
from medmlx_core.layout import require_ncdhw

from mlx_generate_ctmr import fast_fp16, fast_fp32
from mlx_generate_ctmr.attention import project_mask_context, spatial_transformer_ncdhw
from mlx_generate_ctmr.embed import sinusoidal_timestep_embedding
from mlx_generate_ctmr.precision import active_precision
from mlx_generate_ctmr.unet_common import (
    apply_out_head,
    apply_silu_mlp,
    int_sequence,
    parse_unet_topology,
    prefixed_weights,
    refuse_common_unsupported,
    required_weight,
    run_down_blocks,
    run_mid_block,
    run_up_blocks,
)

# One cross-attention token of 10 anatomy-size slots (five organs, five tumors); see
# ``mask_condition.MASK_ANATOMY_SIZE_SLOTS`` for the slot order.
MASK_CONDITION_DIM = 10

PRODUCTION_MASK_UNET_CONSTRUCTOR: MaskUnetConstructor = {
    "spatial_dims": 3,
    "in_channels": 4,
    "out_channels": 4,
    "num_res_blocks": 2,
    "channels": [64, 128, 256, 512],
    "attention_levels": [False, False, True, True],
    "norm_num_groups": 32,
    "norm_eps": 1e-6,
    "resblock_updown": False,
    "num_head_channels": [0, 0, 32, 32],
    "with_conditioning": True,
    "transformer_num_layers": 1,
    "cross_attention_dim": MASK_CONDITION_DIM,
    "num_class_embeds": None,
    "upcast_attention": True,
    "dropout_cattn": 0.0,
    "include_fc": True,
    "use_combined_linear": False,
    "use_flash_attention": False,
}


def anatomy_size_context(
    anatomy_size: HostArray | Array,
    *,
    mx: MlxRuntime,
    cross_attention_dim: int = MASK_CONDITION_DIM,
) -> Array:
    """Convert anatomy context to float32 with trailing ``cross_attention_dim``.

    A vector becomes ``(1, 1, C)`` and a matrix ``(B, 1, C)``. A 3D input
    ``(B, tokens, C)`` is returned with its token dimension unchanged; ``C`` is
    10 for the production constructor. Values are not range-checked here.
    """

    context = mx.array(anatomy_size, dtype=mx.float32)
    if int(context.ndim) == 1:
        if int(context.shape[0]) != cross_attention_dim:
            raise ValueError(
                "anatomy_size length "
                f"{int(context.shape[0])} != cross_attention_dim {cross_attention_dim}"
            )
        return mx.reshape(context, (1, 1, cross_attention_dim))
    if int(context.ndim) == 2:
        if int(context.shape[1]) != cross_attention_dim:
            raise ValueError(
                "anatomy_size last dim "
                f"{int(context.shape[1])} != cross_attention_dim {cross_attention_dim}"
            )
        return mx.reshape(context, (int(context.shape[0]), 1, cross_attention_dim))
    if int(context.ndim) == 3 and int(context.shape[-1]) == cross_attention_dim:
        return context
    raise ValueError(
        "anatomy_size must be [10], [B, 10], or [B, 1, 10]; "
        f"got shape={tuple(int(dim) for dim in context.shape)}"
    )


@dataclass(frozen=True)
class MaskAttentionBlock:
    """Weights and fixed anatomy projection for one block during one sample."""

    weights: Mapping[str, Array]
    projection: Array | tuple[Array, Array]


def prepare_mask_context(
    context: Array, weights: Mapping[str, Array], mx: MlxRuntime,
) -> dict[str, MaskAttentionBlock]:
    """Project this sample's fixed anatomy token(s) once per transformer layer."""
    suffix = ".transformer_blocks.0.attn2.to_v.weight"
    prefixes = (key.removesuffix(suffix) for key in weights if key.endswith(suffix))
    blocks: dict[str, MaskAttentionBlock] = {}
    for prefix in prefixes:
        layer = prefixed_weights(weights, prefix)
        blocks[prefix] = MaskAttentionBlock(layer, project_mask_context(context, layer, mx))
    mx.eval(*(block.projection for block in blocks.values()))
    return blocks


def denoise_mask_unet_ncdhw(
    x: Array,
    timesteps: Array,
    context: Array,
    weights: Mapping[str, Array],
    *,
    constructor: MaskUnetConstructor,
    mx: MlxRuntime,
    prepared_blocks: Mapping[str, MaskAttentionBlock] | None = None,
) -> tuple[Array, Array]:
    """Run the paired-mask UNet once; returns ``(t_emb, eps)``.

    ``x`` is the noisy mask latent ``(N, in_channels, D, H, W)``, ``timesteps`` is
    ``(N,)`` and ``context`` the anatomy-size condition (see
    ``anatomy_size_context``), with batch size 1 or N. ``eps`` is predicted noise
    with ``out_channels`` channels and the input spatial shape; the production
    constructor uses 4 for both channel counts. ``t_emb`` is the sinusoidal
    timestep embedding before its MLP.

    Raises:
        ValueError: If shapes do not match the constructor or it requests an
            unsupported feature.
    """

    require_ncdhw(x, name="mask UNet input")
    _refuse_unsupported(constructor)
    if int(x.shape[1]) != int(constructor["in_channels"]):
        raise ValueError(
            "mask UNet input channels "
            f"{int(x.shape[1])} != in_channels {constructor['in_channels']}"
        )
    if int(timesteps.ndim) != 1:
        raise ValueError("timesteps must be a rank-1 array")
    if int(timesteps.shape[0]) != int(x.shape[0]):
        raise ValueError(
            f"timesteps batch {int(timesteps.shape[0])} != input batch {int(x.shape[0])}"
        )
    cross_attention_dim = int(constructor["cross_attention_dim"])
    conditioning = anatomy_size_context(
        context,
        mx=mx,
        cross_attention_dim=cross_attention_dim,
    )
    if int(conditioning.shape[0]) not in {1, int(x.shape[0])}:
        raise ValueError(
            f"context batch {int(conditioning.shape[0])} must be 1 or input batch {int(x.shape[0])}"
        )

    topology = parse_unet_topology(
        constructor, channels=_channels(constructor), default_resblock_updown=False
    )
    arithmetic = _arithmetic()

    def apply_cross_attention(
        state: Array, prefix: str, n_heads: int
    ) -> Array:
        """Run one cross-attention spatial transformer block."""
        block = None if prepared_blocks is None else prepared_blocks[prefix]
        return spatial_transformer_ncdhw(
            state,
            conditioning,
            prefixed_weights(weights, prefix) if block is None else block.weights,
            projected_context=None if block is None else block.projection,
            num_groups=topology.groups,
            eps=topology.eps,
            num_head_channels=n_heads,
            cross_attention_dim=cross_attention_dim,
            include_fc=topology.include_fc,
            mx=mx,
        )

    t_emb = sinusoidal_timestep_embedding(timesteps.astype(mx.float32), topology.channels[0], mx=mx)
    emb = apply_silu_mlp(t_emb, weights, "time_embed", mx)
    hidden = arithmetic.conv3d_ncdhw(
        x,
        required_weight(weights, "conv_in.conv.weight"),
        required_weight(weights, "conv_in.conv.bias"),
        padding=1,
        mx=mx,
    )
    hidden, skips = run_down_blocks(
        hidden,
        emb,
        weights,
        channels=topology.channels,
        res_blocks=topology.res_blocks,
        attn_levels=topology.attn_levels,
        heads=topology.heads,
        groups=topology.groups,
        eps=topology.eps,
        apply_attention=apply_cross_attention,
        mx=mx,
        arithmetic=arithmetic,
        resblock_updown=False,
    )
    hidden = run_mid_block(
        hidden,
        emb,
        weights,
        heads=topology.heads[-1],
        groups=topology.groups,
        eps=topology.eps,
        apply_attention=apply_cross_attention,
        mx=mx,
        arithmetic=arithmetic,
    )
    hidden = run_up_blocks(
        hidden,
        emb,
        skips,
        weights,
        channels=topology.channels,
        res_blocks=topology.res_blocks,
        attn_levels=topology.attn_levels,
        heads=topology.heads,
        groups=topology.groups,
        eps=topology.eps,
        apply_attention=apply_cross_attention,
        mx=mx,
        arithmetic=arithmetic,
        resblock_updown=False,
        label="mask UNet",
    )
    eps_pred = apply_out_head(
        hidden,
        weights,
        groups=topology.groups,
        eps=topology.eps,
        mx=mx,
        arithmetic=arithmetic,
    )
    return t_emb, eps_pred


def _arithmetic() -> ResidualArithmetic:
    """Return ``fast_fp32``/``fast_fp16`` under fast precisions, or ``medmlx_core.ops`` otherwise.

    ``source-fp32`` keeps this network on the generic ops it was ported with;
    unlike the image UNet it has no CUDA-ordered arithmetic.
    """
    mode = active_precision()
    if mode == "fast-fp16":
        return fast_fp16
    if mode == "fast-fp32":
        return fast_fp32
    return ops


def _channels(constructor: MaskUnetConstructor) -> tuple[int, ...]:
    """Resolve the configured channel widths for the mask UNet."""
    raw = constructor.get("channels", constructor.get("num_channels"))
    if raw is None:
        raise ValueError("constructor must define channels")
    return int_sequence(raw, name="channels")


def _refuse_unsupported(constructor: MaskUnetConstructor) -> None:
    """Raise ValueError for constructor options other than the supported paired-mask UNet (3D,
    conditioned, separate QKV, no class/spacing embedding).
    """
    refuse_common_unsupported(constructor, label="paired-mask UNet")
    if not bool(constructor.get("with_conditioning")):
        raise ValueError("paired-mask UNet dest requires with_conditioning=true")
    if bool(constructor.get("resblock_updown")):
        raise ValueError("paired-mask UNet dest requires resblock_updown=false")
    if constructor.get("num_class_embeds") is not None:
        raise ValueError("paired-mask UNet dest has no class embedding")
    if "include_spacing_input" in constructor and bool(constructor.get("include_spacing_input")):
        raise ValueError("paired-mask UNet dest has no spacing embedding")
    if int(constructor.get("transformer_num_layers", 1)) != 1:
        raise ValueError("paired-mask UNet dest requires transformer_num_layers=1")
    if int(constructor.get("cross_attention_dim", MASK_CONDITION_DIM)) != MASK_CONDITION_DIM:
        raise ValueError(f"paired-mask UNet dest requires cross_attention_dim={MASK_CONDITION_DIM}")
