"""MLX port of ``DiffusionModelUNetMaisi`` (NCDHW, rflow from-mask dest)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array, RflowConstructor

from collections.abc import Mapping, Sequence

from medmlx_core.layout import require_ncdhw

from mlx_generate_ctmr.attention import spatial_attention_ncdhw
from mlx_generate_ctmr.embed import (
    add_class_to_time,
    concat_bottom_region_index,
    concat_spacing,
    concat_top_region_index,
    embed_class,
)
from mlx_generate_ctmr.precision import unet_arithmetic
from mlx_generate_ctmr.unet_common import (
    apply_out_head,
    parse_unet_topology,
    prefixed_weights,
    refuse_common_unsupported,
    required_weight,
    run_down_blocks,
    run_mid_block,
    run_up_blocks,
)
from mlx_generate_ctmr.unet_common import (
    apply_silu_mlp as apply_silu_mlp,
)
from mlx_generate_ctmr.unet_common import (
    bool_sequence as bool_sequence,
)
from mlx_generate_ctmr.unet_common import (
    int_sequence as int_sequence,
)
from mlx_generate_ctmr.unet_common import (
    per_level as per_level,
)


def denoise_unet_ncdhw(
    x: Array,
    timesteps: Array,
    class_labels: Array | None,
    spacing: Array | None,
    weights: Mapping[str, Array],
    *,
    constructor: RflowConstructor,
    mx: MlxRuntime,
    down_block_additional_residuals: Sequence[Array] | None = None,
    mid_block_additional_residual: Array | None = None,
    top_region_index: Array | None = None,
    bottom_region_index: Array | None = None,
) -> tuple[Array, Array]:
    """Run one denoiser pass; returns ``(t_emb, y)``.

    ``x`` is the noisy latent ``(N, in_channels, D, H, W)`` float32 and ``y`` the
    network output ``(N, out_channels, D, H, W)`` (a velocity for rflow-CT/MR, the
    noise estimate for ddpm-ct). ``t_emb`` is the sinusoidal timestep embedding
    ``(N, num_channels[0])``. ``timesteps`` is ``(N,)`` in 0..1000 and
    ``class_labels`` ``(N,)`` int. ``spacing`` is ``(N, 3)`` voxel size in mm
    multiplied by 100 (see ``condition.spacing_tensor_ncdhw``). ``weights`` is a
    flat state dict with Torch tensor layouts (``Linear`` ``(out, in)``).
    ``down_block_additional_residuals`` and ``mid_block_additional_residual`` are
    the ControlNet outputs added to the skip connections and the mid block.

    ``top_region_index``/``bottom_region_index`` are the ``(N, 4)`` ddpm-ct
    body-region one-hot inputs (``include_top_region_index_input`` and
    ``include_bottom_region_index_input``); rflow-ct leaves both ``None``. The
    timestep range, one-hot values, and matching batch sizes are caller
    expectations rather than validations performed by this entry point.

    Raises:
        ValueError: If an input has the wrong shape, a required conditioning input
            is missing, or the constructor requests an unsupported feature.
    """

    require_ncdhw(x, name="unet input")
    _refuse_unsupported(constructor)
    if int(x.shape[1]) != int(constructor["in_channels"]):
        raise ValueError(
            f"unet input channels {int(x.shape[1])} != in_channels {constructor['in_channels']}"
        )

    topology = parse_unet_topology(constructor, default_resblock_updown=True)

    arithmetic = unet_arithmetic()
    t_emb, emb = _condition_embedding(
        timesteps,
        class_labels,
        top_region_index,
        bottom_region_index,
        spacing,
        weights,
        constructor=constructor,
        mx=mx,
    )
    hidden = arithmetic.conv3d_ncdhw(
        x,
        required_weight(weights, "conv_in.conv.weight"),
        required_weight(weights, "conv_in.conv.bias"),
        padding=1,
        mx=mx,
    )
    hidden, skips = apply_down_blocks(
        hidden,
        emb,
        weights,
        channels=topology.channels,
        res_blocks=topology.res_blocks,
        attn_levels=topology.attn_levels,
        heads=topology.heads,
        groups=topology.groups,
        eps=topology.eps,
        include_fc=topology.include_fc,
        resblock_updown=topology.resblock_updown,
        mx=mx,
        down_block_additional_residuals=down_block_additional_residuals,
    )
    hidden = apply_mid_block(
        hidden,
        emb,
        weights,
        heads=topology.heads[-1],
        groups=topology.groups,
        eps=topology.eps,
        include_fc=topology.include_fc,
        mx=mx,
    )
    if mid_block_additional_residual is not None:
        require_ncdhw(mid_block_additional_residual, name="unet mid residual")
        residual = (
            mid_block_additional_residual
            if mid_block_additional_residual.dtype == hidden.dtype
            else mid_block_additional_residual.astype(hidden.dtype)
        )
        hidden = hidden + residual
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
        apply_attention=lambda state, prefix, n_heads: spatial_attention_ncdhw(
            state,
            prefixed_weights(weights, prefix),
            num_groups=topology.groups,
            eps=topology.eps,
            num_head_channels=n_heads,
            include_fc=topology.include_fc,
            mx=mx,
            arithmetic=arithmetic,
        ),
        mx=mx,
        arithmetic=arithmetic,
        resblock_updown=topology.resblock_updown,
    )
    y = apply_out_head(
        hidden,
        weights,
        groups=topology.groups,
        eps=topology.eps,
        mx=mx,
        arithmetic=arithmetic,
    )
    return t_emb, y


def _condition_embedding(
    timesteps: Array,
    class_labels: Array | None,
    top_region_index: Array | None,
    bottom_region_index: Array | None,
    spacing: Array | None,
    weights: Mapping[str, Array],
    *,
    constructor: RflowConstructor,
    mx: MlxRuntime,
) -> tuple[Array, Array]:
    """Build the UNet conditioning vector from the timestep and optional side inputs.

    Returns the sinusoidal timestep embedding and the full embedding: the
    time-MLP output, plus class, top/bottom region-index (N, 4) and spacing
    (N, 3) embeddings as enabled by the constructor. Raises ValueError when an
    enabled input is missing or has the wrong shape.
    """
    arithmetic = unet_arithmetic()
    t_emb = arithmetic.sinusoidal_timestep_embedding(
        timesteps, int(constructor["num_channels"][0]), mx=mx
    )
    emb = apply_silu_mlp(t_emb, weights, "time_embed", mx, arithmetic=arithmetic)
    if constructor.get("num_class_embeds") is not None:
        if class_labels is None:
            raise ValueError("class_labels should be provided when num_class_embeds > 0")
        class_emb = embed_class(
            class_labels.astype(mx.int32),
            required_weight(weights, "class_embedding.weight"),
            mx,
        )
        emb = add_class_to_time(emb, class_emb)
    if constructor.get("include_top_region_index_input"):
        if top_region_index is None:
            raise ValueError(
                "top_region_index should be provided when include_top_region_index_input is true"
            )
        if int(top_region_index.ndim) != 2 or int(top_region_index.shape[-1]) != 4:
            raise ValueError(
                "top_region_index must be [N, 4]; got shape="
                f"{tuple(int(d) for d in top_region_index.shape)}"
            )
        emb = concat_top_region_index(
            emb,
            apply_silu_mlp(
                top_region_index, weights, "top_region_index_layer", mx, arithmetic=arithmetic
            ),
            mx,
        )
    if constructor.get("include_bottom_region_index_input"):
        if bottom_region_index is None:
            raise ValueError(
                "bottom_region_index should be provided when "
                "include_bottom_region_index_input is true"
            )
        if int(bottom_region_index.ndim) != 2 or int(bottom_region_index.shape[-1]) != 4:
            raise ValueError(
                "bottom_region_index must be [N, 4]; got shape="
                f"{tuple(int(d) for d in bottom_region_index.shape)}"
            )
        emb = concat_bottom_region_index(
            emb,
            apply_silu_mlp(
                bottom_region_index,
                weights,
                "bottom_region_index_layer",
                mx,
                arithmetic=arithmetic,
            ),
            mx,
        )
    if constructor.get("include_spacing_input"):
        if spacing is None:
            raise ValueError("spacing should be provided when include_spacing_input is true")
        if int(spacing.ndim) != 2 or int(spacing.shape[-1]) != 3:
            raise ValueError(
                f"spacing must be [N, 3]; got shape={tuple(int(d) for d in spacing.shape)}"
            )
        emb = concat_spacing(
            emb, apply_silu_mlp(spacing, weights, "spacing_layer", mx, arithmetic=arithmetic), mx
        )
    return t_emb, emb


def apply_down_blocks(
    hidden: Array,
    emb: Array,
    weights: Mapping[str, Array],
    *,
    channels: Sequence[int],
    res_blocks: Sequence[int],
    attn_levels: Sequence[bool],
    heads: Sequence[int],
    groups: int,
    eps: float,
    include_fc: bool,
    mx: MlxRuntime,
    down_block_additional_residuals: Sequence[Array] | None,
    resblock_updown: bool = True,
) -> tuple[Array, list[Array]]:
    """Run the NCDHW encoder blocks and collect their intermediate skip tensors.

    When supplied, ControlNet residuals are added to the corresponding skips;
    their count must match the skip count. The returned hidden state includes the
    residual added to the last skip.
    """
    arithmetic = unet_arithmetic()
    return run_down_blocks(
        hidden,
        emb,
        weights,
        channels=channels,
        res_blocks=res_blocks,
        attn_levels=attn_levels,
        heads=heads,
        groups=groups,
        eps=eps,
        apply_attention=lambda state, prefix, n_heads: spatial_attention_ncdhw(
            state,
            prefixed_weights(weights, prefix),
            num_groups=groups,
            eps=eps,
            num_head_channels=n_heads,
            include_fc=include_fc,
            mx=mx,
            arithmetic=arithmetic,
        ),
        mx=mx,
        arithmetic=arithmetic,
        down_block_additional_residuals=down_block_additional_residuals,
        resblock_updown=resblock_updown,
    )


def apply_mid_block(
    hidden: Array,
    emb: Array,
    weights: Mapping[str, Array],
    *,
    heads: int,
    groups: int,
    eps: float,
    include_fc: bool,
    mx: MlxRuntime,
) -> Array:
    """Run the conditioned middle residual-attention-residual blocks in NCDHW order."""
    arithmetic = unet_arithmetic()
    return run_mid_block(
        hidden,
        emb,
        weights,
        heads=heads,
        groups=groups,
        eps=eps,
        apply_attention=lambda state, prefix, n_heads: spatial_attention_ncdhw(
            state,
            prefixed_weights(weights, prefix),
            num_groups=groups,
            eps=eps,
            num_head_channels=n_heads,
            include_fc=include_fc,
            mx=mx,
            arithmetic=arithmetic,
        ),
        mx=mx,
        arithmetic=arithmetic,
    )


def _refuse_unsupported(constructor: RflowConstructor) -> None:
    """Refuse constructors with no MLX destination: CUDA flash attention, the
    mask-generation cross-attention conditioning path, and combined QKV.
    ``resblock_updown=False`` (``ddpm-ct``) and the ``ddpm-ct`` top/bottom
    region-index inputs are both ported; see ``denoise_unet_ncdhw``.
    """
    refuse_common_unsupported(constructor, label="MAISI UNet")
    if bool(constructor.get("with_conditioning")):
        raise ValueError("MAISI UNet dest has with_conditioning=false")
