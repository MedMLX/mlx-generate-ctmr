"""Shared MAISI UNet helper functions. Importing this module does not import MLX."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import (
        Array,
        ConstructorOptions,
        MlpArithmetic,
        ResidualArithmetic,
    )

from medmlx_core import ops
from medmlx_core.layout import require_ncdhw
from medmlx_core.ops import concat_channels_ncdhw

from mlx_generate_ctmr import fast_fp16, fast_fp32
from mlx_generate_ctmr.embed import silu_mlp
from mlx_generate_ctmr.residual import residual_block_ncdhw


@dataclass(frozen=True, slots=True)
class UnetTopology:
    """Validated channel, residual, attention, and normalization schedule."""

    channels: tuple[int, ...]
    res_blocks: tuple[int, ...]
    attn_levels: tuple[bool, ...]
    heads: tuple[int, ...]
    groups: int
    eps: float
    include_fc: bool
    resblock_updown: bool


def parse_unet_topology(
    constructor: Mapping[str, object],
    *,
    channels: tuple[int, ...] | None = None,
    default_resblock_updown: bool = True,
) -> UnetTopology:
    """Extract and validate common UNet/ControlNet level topology from a constructor."""
    resolved_channels = (
        int_sequence(constructor["num_channels"], name="num_channels")
        if channels is None
        else channels
    )
    n_levels = len(resolved_channels)
    res_blocks = per_level(constructor["num_res_blocks"], n_levels, "num_res_blocks")
    attn_levels = bool_sequence(constructor["attention_levels"], name="attention_levels")
    if len(attn_levels) != n_levels:
        raise ValueError("attention_levels length must match num_channels")
    heads = per_level(constructor["num_head_channels"], n_levels, "num_head_channels")
    return UnetTopology(
        channels=resolved_channels,
        res_blocks=res_blocks,
        attn_levels=attn_levels,
        heads=heads,
        groups=int(cast(int, constructor["norm_num_groups"])),
        eps=float(cast(float, constructor["norm_eps"])),
        include_fc=bool(constructor.get("include_fc", True)),
        resblock_updown=bool(constructor.get("resblock_updown", default_resblock_updown)),
    )


def refuse_common_unsupported(constructor: ConstructorOptions, *, label: str) -> None:
    """Reject constructor options not supported by any MLX UNet/ControlNet path."""
    if int(constructor.get("spatial_dims", 3)) != 3:
        raise ValueError(f"{label} dest is 3D NCDHW")
    if bool(constructor.get("use_flash_attention")):
        raise ValueError("CUDA flash attention is not an MLX destination")
    if bool(constructor.get("use_combined_linear")):
        raise ValueError(f"{label} dest uses separate QKV projections")


def apply_silu_mlp(
    array: Array,
    weights: Mapping[str, Array],
    prefix: str,
    mx: MlxRuntime,
    *,
    arithmetic: MlpArithmetic = ops,
) -> Array:
    """Apply the common ``Linear -> SiLU -> Linear`` weight prefix."""

    return silu_mlp(
        array,
        required_weight(weights, f"{prefix}.0.weight"),
        required_weight(weights, f"{prefix}.0.bias"),
        required_weight(weights, f"{prefix}.2.weight"),
        required_weight(weights, f"{prefix}.2.bias"),
        mx,
        arithmetic=arithmetic,
    )


def downsample_conv_ncdhw(
    x: Array,
    weights: Mapping[str, Array],
    prefix: str,
    *,
    mx: MlxRuntime,
    arithmetic: ResidualArithmetic = ops,
) -> Array:
    """``DiffusionUnetDownsample``: a plain stride-2 conv, used when ``resblock_updown`` is false.

    Unlike the resblock-based downsampler, this path does not touch the
    timestep embedding (MONAI's ``forward`` drops ``emb`` for this module).
    """

    return arithmetic.conv3d_ncdhw(
        x,
        required_weight(weights, f"{prefix}.op.conv.weight"),
        required_weight(weights, f"{prefix}.op.conv.bias"),
        padding=1,
        stride=2,
        mx=mx,
    )


def upsample_conv_ncdhw(
    x: Array,
    weights: Mapping[str, Array],
    prefix: str,
    *,
    mx: MlxRuntime,
    arithmetic: ResidualArithmetic = ops,
) -> Array:
    """``WrappedUpsample``: nearest 2x upsample then a 3x3 conv, used when
    ``resblock_updown`` is false. Like the downsample path, ``emb`` is unused.
    """
    weight = required_weight(weights, f"{prefix}.postconv.conv.weight")
    bias = required_weight(weights, f"{prefix}.postconv.conv.bias")
    if arithmetic is fast_fp32 or arithmetic is fast_fp16:
        # Folds the nearest upsampling into the weights instead of forming it.
        return fast_fp32.norm_conv3d_ncdhw(
            x,
            weight,
            bias,
            norm=None,
            num_groups=1,
            eps=0.0,
            apply_silu=False,
            upsample=True,
            mx=mx,
            half=arithmetic is fast_fp16,
        )
    hidden = arithmetic.upsample_nearest_ncdhw(x, mx=mx)
    return arithmetic.conv3d_ncdhw(hidden, weight, bias, padding=1, mx=mx)


def apply_out_head(
    hidden: Array,
    weights: Mapping[str, Array],
    *,
    groups: int,
    eps: float,
    mx: MlxRuntime,
    arithmetic: ResidualArithmetic,
) -> Array:
    """Apply the UNet final ``GroupNorm -> SiLU -> 3x3x3 conv`` head."""
    norm = (required_weight(weights, "out.0.weight"), required_weight(weights, "out.0.bias"))
    out_weight = required_weight(weights, "out.2.conv.weight")
    out_bias = required_weight(weights, "out.2.conv.bias")
    if arithmetic is fast_fp32 or arithmetic is fast_fp16:
        # Final UNet head stays in FP32 so scheduler arithmetic receives FP32 outputs.
        hidden_fp32 = hidden if hidden.dtype == mx.float32 else hidden.astype(mx.float32)
        return fast_fp32.norm_conv3d_ncdhw(
            hidden_fp32,
            out_weight,
            out_bias,
            norm=norm,
            num_groups=groups,
            eps=eps,
            apply_silu=True,
            mx=mx,
        )
    hidden = arithmetic.group_norm_ncdhw(hidden, *norm, num_groups=groups, eps=eps, mx=mx)
    hidden = arithmetic.silu(hidden, mx)
    return arithmetic.conv3d_ncdhw(hidden, out_weight, out_bias, padding=1, mx=mx)


def run_down_blocks(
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
    apply_attention: Callable[[Array, str, int], Array],
    mx: MlxRuntime,
    arithmetic: ResidualArithmetic,
    down_block_additional_residuals: Sequence[Array] | None = None,
    resblock_updown: bool = True,
) -> tuple[Array, list[Array]]:
    """Run the UNet encoder levels, collecting skips and optionally adding ControlNet residuals."""
    skips: list[Array] = [hidden]
    n_levels = len(channels)
    for index, (_out_ch, n_res, has_attn, n_heads) in enumerate(
        zip(channels, res_blocks, attn_levels, heads, strict=True)
    ):
        for res_index in range(n_res):
            hidden = residual_block_ncdhw(
                hidden,
                emb,
                prefixed_weights(weights, f"down_blocks.{index}.resnets.{res_index}"),
                num_groups=groups,
                eps=eps,
                mx=mx,
                arithmetic=arithmetic,
            )
            if has_attn:
                hidden = apply_attention(
                    hidden,
                    f"down_blocks.{index}.attentions.{res_index}",
                    n_heads,
                )
            skips.append(hidden)
        if index != n_levels - 1:
            if resblock_updown:
                hidden = residual_block_ncdhw(
                    hidden,
                    emb,
                    prefixed_weights(weights, f"down_blocks.{index}.downsampler"),
                    num_groups=groups,
                    eps=eps,
                    mx=mx,
                    down=True,
                    arithmetic=arithmetic,
                )
            else:
                hidden = downsample_conv_ncdhw(
                    hidden,
                    weights,
                    f"down_blocks.{index}.downsampler",
                    mx=mx,
                    arithmetic=arithmetic,
                )
            skips.append(hidden)
    if down_block_additional_residuals is not None:
        extras = list(down_block_additional_residuals)
        if len(extras) != len(skips):
            raise ValueError(
                f"ControlNet residuals length {len(extras)} != UNet skip count {len(skips)}"
            )
        for residual in extras:
            require_ncdhw(residual, name="unet down residual")
        skips = [
            skip + (residual if residual.dtype == skip.dtype else residual.astype(skip.dtype))
            for skip, residual in zip(skips, extras, strict=True)
        ]
        # MONAI's in-place addition also updates h, which aliases the last skip.
        hidden = skips[-1]
    return hidden, skips


def run_mid_block(
    hidden: Array,
    emb: Array,
    weights: Mapping[str, Array],
    *,
    heads: int,
    groups: int,
    eps: float,
    apply_attention: Callable[[Array, str, int], Array],
    mx: MlxRuntime,
    arithmetic: ResidualArithmetic,
) -> Array:
    """Run the UNet middle ``resnet -> attention -> resnet`` block."""
    hidden = residual_block_ncdhw(
        hidden,
        emb,
        prefixed_weights(weights, "middle_block.resnet_1"),
        num_groups=groups,
        eps=eps,
        mx=mx,
        arithmetic=arithmetic,
    )
    hidden = apply_attention(hidden, "middle_block.attention", heads)
    return residual_block_ncdhw(
        hidden,
        emb,
        prefixed_weights(weights, "middle_block.resnet_2"),
        num_groups=groups,
        eps=eps,
        mx=mx,
        arithmetic=arithmetic,
    )


def run_up_blocks(
    hidden: Array,
    emb: Array,
    skips: list[Array],
    weights: Mapping[str, Array],
    *,
    channels: Sequence[int],
    res_blocks: Sequence[int],
    attn_levels: Sequence[bool],
    heads: Sequence[int],
    groups: int,
    eps: float,
    apply_attention: Callable[[Array, str, int], Array],
    mx: MlxRuntime,
    arithmetic: ResidualArithmetic,
    resblock_updown: bool = True,
    label: str = "UNet",
) -> Array:
    """Run the UNet decoder levels, consuming encoder skips in reverse."""
    n_levels = len(channels)
    reversed_res = list(reversed(res_blocks))
    reversed_attn = list(reversed(attn_levels))
    reversed_heads = list(reversed(heads))
    remaining = skips
    for index in range(n_levels):
        n_res = reversed_res[index] + 1
        if len(remaining) < n_res:
            raise ValueError(
                f"{label} skip list too short: need {n_res} for "
                f"up_blocks.{index}, have {len(remaining)}"
            )
        res_samples = remaining[-n_res:]
        remaining = remaining[:-n_res]
        has_attn = reversed_attn[index]
        n_heads = reversed_heads[index]
        for res_index in range(n_res):
            skip = res_samples[-1]
            res_samples = res_samples[:-1]
            hidden = concat_channels_ncdhw(hidden, skip, mx)
            hidden = residual_block_ncdhw(
                hidden,
                emb,
                prefixed_weights(weights, f"up_blocks.{index}.resnets.{res_index}"),
                num_groups=groups,
                eps=eps,
                mx=mx,
                arithmetic=arithmetic,
            )
            if has_attn:
                hidden = apply_attention(
                    hidden,
                    f"up_blocks.{index}.attentions.{res_index}",
                    n_heads,
                )
        if index != n_levels - 1:
            if resblock_updown:
                hidden = residual_block_ncdhw(
                    hidden,
                    emb,
                    prefixed_weights(weights, f"up_blocks.{index}.upsampler"),
                    num_groups=groups,
                    eps=eps,
                    mx=mx,
                    up=True,
                    arithmetic=arithmetic,
                )
            else:
                hidden = upsample_conv_ncdhw(
                    hidden,
                    weights,
                    f"up_blocks.{index}.upsampler",
                    mx=mx,
                    arithmetic=arithmetic,
                )
    if remaining:
        raise ValueError(f"{label} skip list leftover after up blocks: {len(remaining)}")
    return hidden


def prefixed_weights(weights: Mapping[str, Array], prefix: str) -> dict[str, Array]:
    """Return a new dict with ``prefix.`` stripped; array values are shared."""

    start = prefix + "."
    return {key[len(start) :]: value for key, value in weights.items() if key.startswith(start)}


def required_weight(weights: Mapping[str, Array], key: str) -> Array:
    """Fetch one required tensor or fail fast with its full key."""

    if key not in weights:
        raise ValueError(f"UNet weights missing: {key}")
    return weights[key]


def int_sequence(values: object, *, name: str) -> tuple[int, ...]:
    """Validate a plain integer sequence."""

    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of integers")
    result: list[int] = []
    for value in cast(Sequence[object], values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must contain only integers")
        result.append(value)
    return tuple(result)


def bool_sequence(values: object, *, name: str) -> tuple[bool, ...]:
    """Validate a plain boolean sequence."""

    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of booleans")
    result: list[bool] = []
    for value in cast(Sequence[object], values):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must contain only booleans")
        result.append(value)
    return tuple(result)


def per_level(value: object, n_levels: int, name: str) -> tuple[int, ...]:
    """Expand one int or validate one per-level sequence."""

    if isinstance(value, int) and not isinstance(value, bool):
        return (int(value),) * n_levels
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = int_sequence(cast(Sequence[object], value), name=name)
        if len(out) != n_levels:
            raise ValueError(f"{name} length {len(out)} != num_channels {n_levels}")
        return out
    raise ValueError(f"{name} must be int or sequence")
