"""Fast FP16 1-MMA NAX arithmetic for the image UNet, ControlNet, mask UNet and VAE decoder.

Shares the fused block structure of ``fast_fp32`` while running 3x3x3 NAX
convolutions in native 1-MMA FP16 mode (``EXACT=False`` in ``medmlx_core.nax_conv``,
still accumulating in FP32) and 32-wide self-attention through the FP16 NAX flash
kernel (``_HALF_SOURCE`` in ``medmlx_core.flash_attention``, with FP32 online
softmax and accumulation).

GroupNorm statistics, time and conditioning embeddings, scheduler arithmetic,
and final UNet/VAE output heads remain in FP32 for numerical stability.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array

from medmlx_core.ops import (
    avg_pool3d_ncdhw as avg_pool3d_ncdhw,
)
from medmlx_core.ops import (
    linear as _ops_linear,
)
from medmlx_core.ops import (
    silu as silu,
)
from medmlx_core.ops import (
    upsample_nearest_ncdhw as upsample_nearest_ncdhw,
)

from mlx_generate_ctmr import fast_fp32
from mlx_generate_ctmr.embed import (
    sinusoidal_timestep_embedding as sinusoidal_timestep_embedding,
)
from mlx_generate_ctmr.source_vae import (
    upsample_trilinear_ncdhw as upsample_trilinear_ncdhw,
)


def unet_fits_single_slab(
    *,
    batch: int,
    spatial: tuple[int, int, int],
    in_channels: int,
    channels: Sequence[int],
    has_decoder: bool = True,
) -> bool:
    """Whether every UNet/ControlNet 1-MMA FP16 NAX conv fits in one slab (compile-safe)."""
    return fast_fp32.unet_fits_single_slab(
        batch=batch,
        spatial=spatial,
        in_channels=in_channels,
        channels=channels,
        has_decoder=has_decoder,
        exact=False,
    )


def prepare_unet_weights(weights: Mapping[str, Array], mx: MlxRuntime) -> None:
    """Pre-pack 3x3x3 filters in FP16 for 1-MMA NAX (keeping out head and cond encoder FP32)."""
    fast_fp32.prepare_unet_weights(weights, mx, half=True)


def drop_packed_weights(weights: Iterable[Array]) -> None:
    """Forget cached packed weights for ``weights``."""
    fast_fp32.drop_packed_weights(weights)


def linear(array: Array, weight: Array, bias: Array | None, mx: MlxRuntime) -> Array:
    """Keep FP32 inputs (time and conditioning embeddings) in FP32; run FP16 tokens in FP16."""
    if array.dtype == mx.float16:
        w = weight if weight.dtype == mx.float16 else weight.astype(mx.float16)
        b = (
            None
            if bias is None
            else (bias if bias.dtype == mx.float16 else bias.astype(mx.float16))
        )
        return _ops_linear(array, w, b, mx)
    return _ops_linear(array, weight, bias, mx)


def group_norm_ncdhw(
    array: Array,
    weight: Array,
    bias: Array,
    *,
    num_groups: int,
    eps: float,
    mx: MlxRuntime,
    apply_silu: bool = False,
) -> Array:
    """Group norm with FP32 statistics and FP16 output."""
    return fast_fp32.group_norm_ncdhw(
        array,
        weight,
        bias,
        num_groups=num_groups,
        eps=eps,
        mx=mx,
        apply_silu=apply_silu,
        half=True,
    )


def pointwise_conv_ncdhw(
    array: Array, weight: Array, bias: Array | None, *, mx: MlxRuntime
) -> Array:
    """1x1x1 convolution as an FP16 ``(O, C) @ (B, C, DHW)`` matmul."""
    return fast_fp32.pointwise_conv_ncdhw(array, weight, bias, mx=mx, half=True)


def conv3d_ncdhw(
    array: Array,
    weight: Array,
    bias: Array | None,
    *,
    padding: int,
    mx: MlxRuntime,
    stride: int = 1,
) -> Array:
    """NCDHW 1-MMA FP16 NAX convolution (FP32 accumulation, FP16 output)."""
    return fast_fp32.conv3d_ncdhw(
        array, weight, bias, padding=padding, mx=mx, stride=stride, half=True
    )


def norm_conv3d_ncdhw(
    array: Array,
    weight: Array,
    bias: Array,
    *,
    norm: tuple[Array, Array] | None,
    num_groups: int,
    eps: float,
    apply_silu: bool,
    mx: MlxRuntime,
    upsample: bool = False,
    residual: Array | None = None,
) -> Array:
    """Fused FP32-stats GroupNorm + SiLU + 1-MMA FP16 NAX conv (+ FP32 residual epilogue)."""
    return fast_fp32.norm_conv3d_ncdhw(
        array,
        weight,
        bias,
        norm=norm,
        num_groups=num_groups,
        eps=eps,
        apply_silu=apply_silu,
        mx=mx,
        upsample=upsample,
        residual=residual,
        half=True,
    )


def residual_block_ncdhw(
    x: Array,
    emb: Array,
    weights: Mapping[str, Array],
    *,
    num_groups: int,
    eps: float,
    mx: MlxRuntime,
    up: bool = False,
    down: bool = False,
) -> Array:
    """Fused residual block with FP32 time-embedding/GroupNorm stats and 1-MMA FP16 NAX convs."""
    return fast_fp32.residual_block_ncdhw(
        x, emb, weights, num_groups=num_groups, eps=eps, mx=mx, up=up, down=down, half=True
    )


def vae_resblock_ncdhw(
    state: list[Array],
    conv1: tuple[Array, Array],
    conv2: tuple[Array, Array],
    norm1: tuple[Array, Array],
    norm2: tuple[Array, Array],
    shortcut: tuple[Array, Array] | None,
    *,
    num_groups: int,
    eps: float,
    mx: MlxRuntime,
) -> Array:
    """Fused ``MaisiResBlock`` with FP32 GroupNorm stats and 1-MMA FP16 NAX convs."""
    return fast_fp32.vae_resblock_ncdhw(
        state,
        conv1,
        conv2,
        norm1,
        norm2,
        shortcut,
        num_groups=num_groups,
        eps=eps,
        mx=mx,
        half=True,
    )


def trilinear_conv3d_ncdhw(array: Array, weight: Array, bias: Array, *, mx: MlxRuntime) -> Array:
    """Padding-1 3x3x3 1-MMA FP16 NAX convolution over fused trilinear 2x upsampling."""
    return fast_fp32.trilinear_conv3d_ncdhw(array, weight, bias, mx=mx, half=True)


def self_attention_tokens(
    tokens: Array,
    weights: Mapping[str, Array],
    *,
    heads: int,
    scale: float,
    include_fc: bool,
    mx: MlxRuntime,
    prefix: str = "attn",
    qkv_bias: bool = True,
) -> Array:
    """FP16 Q/K/V projections and 1-MMA FP16 NAX flash attention with FP32 softmax."""
    return fast_fp32.self_attention_tokens(
        tokens,
        weights,
        heads=heads,
        scale=scale,
        include_fc=include_fc,
        mx=mx,
        prefix=prefix,
        qkv_bias=qkv_bias,
        half=True,
    )


def attention(query: Array, key: Array, value: Array, *, scale: float, mx: MlxRuntime) -> Array:
    """MLX fused attention on ``(B, H, L, D)`` heads."""
    return mx.fast.scaled_dot_product_attention(query, key, value, scale=scale)


def attention_projection(array: Array, weight: Array, bias: Array, mx: MlxRuntime) -> Array:
    """Attention output projection matching ``array`` precision."""
    return linear(array, weight, bias, mx)
