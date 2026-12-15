"""Fast FP32 arithmetic for the image UNet, ControlNet and VAE decoder.

Implements the same arithmetic surface as ``source_fp32``/``source_vae`` with
native kernels ported from lesiondiffusion-mlx, and adds fused residual and
attention blocks that callers select with ``arithmetic is fast_fp32``:

* 3x3x3 convolutions run as implicit GEMMs on the M5 neural accelerators
  (``medmlx_core.nax_conv``) in its exact split-FP16 mode: FP32 accumulation
  with about ``2^-22`` relative product error, not TF32. A preceding group norm
  and SiLU are applied while packing the input, the residual block's time
  embedding is a per-batch bias, and the skip path is added to the FP32 sum
  before the single FP32 store. A nearest 2x upsampling is folded into the
  weights, and the VAE's trilinear 2x upsampling is computed while packing, so
  neither upsampled tensor is stored. Other GPUs and ``MLX_GENERATE_NAX_CONV=0``
  use MLX's FP32 ``conv3d`` after a separate group norm.
* Group normalization uses a shifted-sum chunk reduction (``medmlx_core.group_norm``).
* Self-attention over 32-wide heads uses ``medmlx_core.flash_attention`` without
  materializing scores, so the attention scratch budget does not apply.
* Pointwise convolutions are FP32 matmuls on the NCDHW layout.

Every operation accumulates in FP32, but neither reduction order nor the CUDA
elementary-function approximations of the source path are reproduced, so
results agree with ``source_fp32`` to FP32 rounding rather than bitwise.
The split-FP16 operands need ``|value| < 65504``; inputs reaching a convolution
through a fused group norm are normalized, and a non-finite overflow in the
others surfaces through the samplers' existing finiteness checks. VAE
convolutions ignore ``num_splits``: splitting only bounds memory and does not
change the convolution result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel, MlxRuntime

    from mlx_generate_ctmr._types import Array

import math
import weakref
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache

from medmlx_core import ops
from medmlx_core.flash_attention import flash_attention, flash_eligible
from medmlx_core.group_norm import (
    GROUP_NORM_CHUNK,
    GROUP_NORM_THREADS,
    group_norm_affine,
    group_norm_affine_from_partials,
    native_group_norm,
    native_group_norm_eligible,
)
from medmlx_core.nax_conv import nax_available as _core_nax_available
from medmlx_core.nax_conv import nax_conv3d as _core_nax_conv3d
from medmlx_core.nax_conv import nax_group_norm_conv3d as _core_nax_group_norm_conv3d
from medmlx_core.nax_conv import nax_single_slab as _core_nax_single_slab
from medmlx_core.nax_conv import pack_upsample_weight as _core_pack_upsample_weight
from medmlx_core.nax_conv import pack_weight as _core_pack_weight
from medmlx_core.ops import (
    avg_pool3d_ncdhw as avg_pool3d_ncdhw,
)
from medmlx_core.ops import (
    linear as linear,
)
from medmlx_core.ops import (
    silu as silu,
)
from medmlx_core.ops import (
    upsample_nearest_ncdhw as upsample_nearest_ncdhw,
)
from medmlx_core.small_channel_conv import small_channel_conv3d, small_channel_conv3d_eligible

from mlx_generate_ctmr.embed import (
    sinusoidal_timestep_embedding as sinusoidal_timestep_embedding,
)
from mlx_generate_ctmr.source_vae import (
    upsample_trilinear_ncdhw as upsample_trilinear_ncdhw,
)

_NAX_DISABLE_ENV = "MLX_GENERATE_NAX_CONV"

# Packed weights keyed by (id(weight), upsample). The weak reference both
# validates that the id still names the same array and evicts on collection.
_packed: dict[tuple[int, bool], tuple[weakref.ref[Array], Array]] = {}
_VAE_SLAB_THRESHOLD = 2 * 1024**3  # bytes per full-resolution output feature map


def _nax_available(mx: MlxRuntime) -> bool:
    """Return whether this process should use NAX 3D convolutions."""
    return _core_nax_available(mx, disable_env=_NAX_DISABLE_ENV)


def unet_fits_single_slab(
    *,
    batch: int,
    spatial: tuple[int, int, int],
    in_channels: int,
    channels: Sequence[int],
    has_decoder: bool = True,
) -> bool:
    """Whether every UNet/ControlNet NAX 3x3x3 conv runs in a single slab (compile-safe)."""
    depth, height, width = spatial
    level_channels = tuple(int(ch) for ch in channels)
    checks: list[tuple[int, int, int, int, int]] = [
        (depth, height, width, in_channels, level_channels[0])
    ]
    n_levels = len(level_channels)
    for level, ch in enumerate(level_channels):
        scale = 1 << level
        d_i, h_i, w_i = depth // scale, height // scale, width // scale
        checks.append((d_i, h_i, w_i, ch, ch))
        if has_decoder:
            concat_ch = ch + level_channels[min(level + 1, n_levels - 1)]
            checks.append((d_i, h_i, w_i, concat_ch, ch))
    return all(
        _core_nax_single_slab(
            batch,
            d,
            h,
            w,
            c_in,
            exact=True,
            stride=1,
            upsample=False,
            out_channels=c_out,
        )
        for d, h, w, c_in, c_out in checks
    )


def _pack(weight: Array, *, upsample: bool, mx: MlxRuntime) -> Array:
    """Cache packed convolution weights for the selected upsampling mode."""
    key = (id(weight), upsample)
    hit = _packed.get(key)
    if hit is not None and hit[0]() is weight:
        return hit[1]
    packed = (
        _core_pack_upsample_weight(weight, mx, layout="ncdhw")
        if upsample
        else _core_pack_weight(weight, mx, layout="ncdhw")
    )

    def _evict(ref: weakref.ref[Array]) -> None:
        current = _packed.get(key)
        if current is not None and current[0] is ref:
            _packed.pop(key, None)

    _packed[key] = (weakref.ref(weight, _evict), packed)
    return packed


def prepare_unet_weights(weights: Mapping[str, Array], mx: MlxRuntime) -> None:
    """Materialize the fixed NAX filters before tracing a repeated diffusion step.

    Packing inside the compiled function repeats the split-FP16 conversion
    at each timestep. Evaluate one filter at a time to release its temporaries.
    """
    if not _nax_available(mx):
        return
    for name, weight in weights.items():
        if tuple(weight.shape[2:]) != (3, 3, 3):
            continue
        upsample = name.endswith(
            (".upsampler.postconv.conv.weight", ".upsampler.conv1.conv.weight")
        )
        mx.eval(_pack(weight, upsample=upsample, mx=mx))


def drop_packed_weights(weights: Iterable[Array]) -> None:
    """Forget the packed copies of ``weights``; a later use packs them again."""
    ids = {id(weight) for weight in weights}
    for key in [key for key in _packed if key[0] in ids]:
        del _packed[key]


def _use_nax(array: Array, weight: Array, mx: MlxRuntime) -> bool:
    """Choose the accelerator convolution path when its constraints are met."""
    return (
        array.dtype == mx.float32
        and tuple(int(n) for n in weight.shape[2:]) == (3, 3, 3)
        and _nax_available(mx)
    )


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
    """Group norm with FP32 statistics and an optional fused SiLU."""
    if native_group_norm_eligible(array, num_groups):
        return native_group_norm(
            array, weight, bias, groups=num_groups, eps=eps, silu=apply_silu, mx=mx
        )
    hidden = ops.group_norm_ncdhw(array, weight, bias, num_groups=num_groups, eps=eps, mx=mx)
    return silu(hidden, mx) if apply_silu else hidden


def pointwise_conv_ncdhw(
    array: Array, weight: Array, bias: Array | None, *, mx: MlxRuntime
) -> Array:
    """1x1x1 convolution as an FP32 ``(O, C) @ (B, C, DHW)`` matmul without layout copies."""
    batch, channels = int(array.shape[0]), int(array.shape[1])
    spatial = tuple(int(n) for n in array.shape[2:])
    out = mx.reshape(weight, (int(weight.shape[0]), channels)) @ mx.reshape(
        array, (batch, channels, math.prod(spatial))
    )
    if bias is not None:
        out = out + mx.reshape(bias, (-1, 1))
    return mx.reshape(out, (batch, int(weight.shape[0]), *spatial))


def conv3d_ncdhw(
    array: Array,
    weight: Array,
    bias: Array | None,
    *,
    padding: int,
    mx: MlxRuntime,
    stride: int = 1,
) -> Array:
    """NCDHW convolution with a Torch ``(O, C, K, K, K)`` weight; see the module notes."""
    kernel = int(weight.shape[2])
    if kernel == 1 and padding == 0 and stride == 1:
        return pointwise_conv_ncdhw(array, weight, bias, mx=mx)
    if (
        int(weight.shape[1]) == 1
        and small_channel_conv3d_eligible(
            array, weight, layout="ncdhw", padding=padding, stride=stride
        )
    ):
        return small_channel_conv3d(array, weight, bias, layout="ncdhw", mx=mx)
    if padding == 1 and stride in (1, 2) and _use_nax(array, weight, mx):
        return _core_nax_conv3d(
            array,
            _pack(weight, upsample=False, mx=mx),
            _bias(weight, bias, mx),
            layout="ncdhw",
            stride=stride,
            mx=mx,
        )
    if small_channel_conv3d_eligible(
        array, weight, layout="ncdhw", padding=padding, stride=stride
    ):
        return small_channel_conv3d(array, weight, bias, layout="ncdhw", mx=mx)
    return ops.conv3d_ncdhw(array, weight, bias, padding=padding, stride=stride, mx=mx)


def _bias(weight: Array, bias: Array | None, mx: MlxRuntime) -> Array:
    """Return the bias or a zero bias for the output channels."""
    return mx.zeros((int(weight.shape[0]),), dtype=mx.float32) if bias is None else bias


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
    """``conv(upsample?(silu?(norm?(x)))) + bias (+ residual)`` for padding-1 3x3x3 kernels.

    ``bias`` is ``(O,)`` or a per-batch ``(B, O)``. ``norm`` is the group-norm
    ``(weight, bias)``; ``upsample`` is nearest 2x. On the NAX path the
    normalization, SiLU and upsampling happen while packing/indexing the input
    and bias and residual are added to the FP32 accumulator.
    """
    if _use_nax(array, weight, mx):
        if norm is not None and native_group_norm_eligible(array, num_groups):
            return _core_nax_group_norm_conv3d(
                array,
                norm[0],
                norm[1],
                _pack(weight, upsample=upsample, mx=mx),
                bias,
                groups=num_groups,
                eps=eps,
                layout="ncdhw",
                activation="silu" if apply_silu else "none",
                upsample=upsample,
                residual=residual,
                mx=mx,
            )
        if norm is None:
            return _core_nax_conv3d(
                array,
                _pack(weight, upsample=upsample, mx=mx),
                bias,
                layout="ncdhw",
                affine=None,
                silu=apply_silu,
                upsample=upsample,
                residual=residual,
                mx=mx,
            )
    hidden = array
    if norm is not None:
        hidden = group_norm_ncdhw(
            hidden, norm[0], norm[1], num_groups=num_groups, eps=eps, apply_silu=apply_silu, mx=mx
        )
    elif apply_silu:
        hidden = silu(hidden, mx)
    if upsample:
        hidden = upsample_nearest_ncdhw(hidden, mx=mx)
    out = ops.conv3d_ncdhw(hidden, weight, None, padding=1, mx=mx)
    out = out + mx.reshape(bias, (*tuple(int(n) for n in bias.shape), 1, 1, 1))
    return out if residual is None else residual + out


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
    """Fused counterpart of ``residual.residual_block_ncdhw`` (validated by the caller).

    The time embedding projection joins conv1's bias per batch item; the skip
    path, after its optional 1x1x1 projection, joins conv2's accumulator.
    Average pooling does not commute with SiLU, so ``down`` blocks normalize
    separately before pooling. The projection runs on the smaller grid: after
    pooling, as in the source, and before nearest upsampling, which yields the
    same values on an eighth of the voxels.
    """
    temb = linear(silu(emb, mx), weights["time_emb_proj.weight"], weights["time_emb_proj.bias"], mx)
    bias1 = mx.reshape(weights["conv1.conv.bias"], (1, -1)) + temb
    norm1 = (weights["norm1.weight"], weights["norm1.bias"])
    project = int(x.shape[1]) != int(weights["conv1.conv.weight"].shape[0])

    def project_skip(skip: Array) -> Array:
        """Project the residual skip when its channels require it."""
        if not project:
            return skip
        return pointwise_conv_ncdhw(
            skip,
            weights["skip_connection.conv.weight"],
            weights["skip_connection.conv.bias"],
            mx=mx,
        )

    if down:
        skip = project_skip(avg_pool3d_ncdhw(x, mx=mx))
        hidden = avg_pool3d_ncdhw(
            group_norm_ncdhw(x, *norm1, num_groups=num_groups, eps=eps, apply_silu=True, mx=mx),
            mx=mx,
        )
        hidden = norm_conv3d_ncdhw(
            hidden,
            weights["conv1.conv.weight"],
            bias1,
            norm=None,
            num_groups=num_groups,
            eps=eps,
            apply_silu=False,
            mx=mx,
        )
    else:
        skip = project_skip(x)
        if up:
            skip = upsample_nearest_ncdhw(skip, mx=mx)
        hidden = norm_conv3d_ncdhw(
            x,
            weights["conv1.conv.weight"],
            bias1,
            norm=norm1,
            num_groups=num_groups,
            eps=eps,
            apply_silu=True,
            upsample=up,
            mx=mx,
        )
    return norm_conv3d_ncdhw(
        hidden,
        weights["conv2.conv.weight"],
        weights["conv2.conv.bias"],
        norm=(weights["norm2.weight"], weights["norm2.bias"]),
        num_groups=num_groups,
        eps=eps,
        apply_silu=True,
        residual=skip,
        mx=mx,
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
    """Fused ``MaisiResBlock``: GN-SiLU-conv twice, with the skip in conv2's accumulator.

    ``state`` holds the block input and is emptied, so a caller that keeps no
    other reference lets the input be freed once the skip no longer needs it.
    conv1, the optional 1x1x1 shortcut and conv2 are evaluated one after another.
    At the decoder's full resolution each tensor is gigabytes, and without these
    boundaries MLX schedules the shortcut and conv1 together and keeps the input,
    both packed convolution copies and both outputs alive at once. Evaluation
    boundaries do not change any value.
    """
    # At the released CT resolution a single 64-channel feature map exceeds
    # 2 GiB. The 64/128-channel NAX convolutions use unsplit tap reductions.
    shape = state[0].shape
    hidden_probe = state[0] if shape[1] == 64 else state[0][:, :64]
    if (
        shape[0] == 1 and shape[1] in (64, 128) and conv1[0].shape[0] == 64
        and conv2[0].shape == (64, 64, 3, 3, 3) and num_groups == 32
        and math.prod(shape[2:]) * 64 * 4 >= _VAE_SLAB_THRESHOLD
        and shape[3] * shape[4] % 4 == 0 and _use_nax(state[0], conv1[0], mx)
        and native_group_norm_eligible(state[0], num_groups)
        and native_group_norm_eligible(hidden_probe, num_groups)
    ):
        return _slabbed_vae_resblock(
            state, conv1, conv2, norm1, norm2, shortcut, num_groups=num_groups, eps=eps, mx=mx
        )
    array = state.pop()
    hidden = norm_conv3d_ncdhw(
        array, *conv1, norm=norm1, num_groups=num_groups, eps=eps, apply_silu=True, mx=mx
    )
    mx.eval(hidden)
    skip = array if shortcut is None else conv3d_ncdhw(array, *shortcut, padding=0, mx=mx)
    del array
    mx.eval(skip)
    output = norm_conv3d_ncdhw(
        hidden,
        *conv2,
        norm=norm2,
        num_groups=num_groups,
        eps=eps,
        apply_silu=True,
        residual=skip,
        mx=mx,
    )
    del hidden, skip
    mx.eval(output)
    return output


_SLAB_PARTIAL = r"""
const uint GROUP_SIZE = dims[0], CHUNKS = dims[1], CHANNEL_ELEMS = dims[2];
const uint ANCHOR_STRIDE = dims[3];
const uint chunk = threadgroup_position_in_grid.x;
const uint c = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint g = c / GROUP_SIZE;
const float shift = float(anchor[ulong(g * GROUP_SIZE) * ANCHOR_STRIDE]);
const ulong base = ulong(c) * CHANNEL_ELEMS + chunk * CHUNK;
float s = 0.0f, ss = 0.0f;
for (uint i = tid * 4; i < CHUNK; i += TG * 4) {
  const float4 v = float4(*reinterpret_cast<const device vec<float, 4>*>(slab + base + i)) - shift;
  s += v.x + v.y + v.z + v.w;
  ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
}
threadgroup float reduced[2][TG / 32];
s = simd_sum(s);
ss = simd_sum(ss);
if (thread_index_in_simdgroup == 0) {
  reduced[0][simdgroup_index_in_threadgroup] = s;
  reduced[1][simdgroup_index_in_threadgroup] = ss;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
  float a = 0.0f, b = 0.0f;
  for (uint i = 0; i < TG / 32; i++) { a += reduced[0][i]; b += reduced[1][i]; }
  partials[(c * CHUNKS + chunk) * 2] = a;
  partials[(c * CHUNKS + chunk) * 2 + 1] = b;
}
"""


@lru_cache(maxsize=4)
def _slab_partial_kernel(mx: MlxRuntime) -> MetalKernel:
    """Compile the chunked partial-reduction kernel matching ``medmlx_core.group_norm``."""
    return mx.fast.metal_kernel(
        name="ctmr_vae_slab_group_partial",
        input_names=["slab", "anchor", "dims"],
        output_names=["partials"],
        source=_SLAB_PARTIAL,
    )


def _slabbed_vae_resblock(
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
    """Run both 3x3x3 convolutions with one halo plane and whole-volume group statistics.

    Hidden slabs are retired as the second convolution consumes them. Project the
    shortcut for the same slab so its full-resolution tensor never has to coexist
    with the input and the hidden feature map.
    """
    source = state.pop()
    _, _, depth, height, width = (int(dim) for dim in source.shape)
    spans = [(start, min(start + 8, depth)) for start in range(0, depth, 8)]
    affine = group_norm_affine(source, *norm1, groups=num_groups, eps=eps, mx=mx)
    packed = _pack(conv1[0], upsample=False, mx=mx)
    channels = conv1[0].shape[0]
    group_size = channels // num_groups
    plane_elems = height * width
    chunk_aligned_slabs = plane_elems % GROUP_NORM_CHUNK == 0
    partial_kernel = _slab_partial_kernel(mx) if chunk_aligned_slabs else None
    pending: deque[Array] = deque()
    slab_partials: list[Array] = []
    anchor_stride = (spans[0][1] - spans[0][0]) * plane_elems
    for start, stop in spans:
        left, right = max(0, start - 1), min(depth, stop + 1)
        window = _core_nax_conv3d(
            source[:, :, left:right],
            packed,
            conv1[1],
            layout="ncdhw",
            affine=affine,
            silu=True,
            mx=mx,
        )
        slab = mx.contiguous(window[:, :, start - left : stop - left])
        mx.eval(slab)
        pending.append(slab)
        if partial_kernel is not None:
            channel_elems = (stop - start) * plane_elems
            chunks = channel_elems // GROUP_NORM_CHUNK
            dims = mx.array(
                [group_size, chunks, channel_elems, anchor_stride], dtype=mx.uint32
            )
            part = partial_kernel(
                inputs=[slab, pending[0], dims],
                template=[("CHUNK", GROUP_NORM_CHUNK), ("TG", GROUP_NORM_THREADS)],
                grid=(GROUP_NORM_THREADS * chunks, channels, 1),
                threadgroup=(GROUP_NORM_THREADS, 1, 1),
                output_shapes=[(num_groups, group_size, chunks, 2)],
                output_dtypes=[mx.float32],
            )[0]
            mx.eval(part)
            slab_partials.append(part)
        del window, slab

    if chunk_aligned_slabs:
        partials = mx.reshape(mx.concatenate(slab_partials, axis=2), (-1,))
        affine = group_norm_affine_from_partials(
            pending[0],
            partials,
            norm2[0],
            norm2[1],
            batch=1,
            groups=num_groups,
            channels=channels,
            size=group_size * depth * plane_elems,
            anchor_channel_stride=anchor_stride,
            eps=eps,
            mx=mx,
        )
        mx.eval(affine)
        del slab_partials, partials
    else:
        # Unaligned small spatial planes (e.g. unit-test grids) cannot split chunks cleanly
        # at depth boundaries; assemble a few groups at a time to match native order.
        channel_step = group_size * max(1, 16 // group_size)
        affines: list[Array] = []
        for start in range(0, channels, channel_step):
            stop = min(start + channel_step, channels)
            group = mx.concatenate([part[:, start:stop] for part in pending], axis=2)
            factors = group_norm_affine(
                group, norm2[0][start:stop], norm2[1][start:stop],
                groups=(stop - start) // group_size, eps=eps, mx=mx,
            )
            mx.eval(factors)
            affines.append(factors)
            del group
        affine = mx.concatenate(affines)
    packed = _pack(conv2[0], upsample=False, mx=mx)
    previous_edge: Array | None = None
    finished: list[Array] = []
    for start, stop in spans:
        current = pending.popleft()
        neighbors = [current] if previous_edge is None else [previous_edge, current]
        if pending:
            neighbors.append(pending[0][:, :, :1])
        left, right = max(0, start - 1), min(depth, stop + 1)
        skip = source[:, :, left:right]
        if shortcut is not None:
            skip = pointwise_conv_ncdhw(skip, *shortcut, mx=mx)
        window = _core_nax_conv3d(
            mx.concatenate(neighbors, axis=2), packed, conv2[1],
            layout="ncdhw", affine=affine, silu=True, residual=skip, mx=mx,
        )
        slab = mx.contiguous(window[:, :, start - left : stop - left])
        previous_edge = mx.contiguous(current[:, :, -1:])
        mx.eval(slab, previous_edge)
        finished.append(slab)
        del skip, current, neighbors, window, slab
    del source
    result = mx.concatenate(finished, axis=2)
    mx.eval(result)
    return result


def trilinear_conv3d_ncdhw(array: Array, weight: Array, bias: Array, *, mx: MlxRuntime) -> Array:
    """Padding-1 3x3x3 convolution of the source VAE's trilinear 2x upsampling of ``array``.

    On the NAX path the upsampling is computed while packing the convolution
    input with the arithmetic of ``source_vae.upsample_trilinear_ncdhw``, so the
    eight-times-larger upsampled tensor is never stored and the values match
    the materialized sequence used elsewhere.
    """
    if _use_nax(array, weight, mx):
        return _core_nax_conv3d(
            array, _pack(weight, upsample=False, mx=mx), bias, layout="ncdhw", trilinear=True, mx=mx
        )
    return conv3d_ncdhw(upsample_trilinear_ncdhw(array, mx=mx), weight, bias, padding=1, mx=mx)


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
    """Q/K/V projections, multi-head self-attention and optional ``out_proj`` on ``(B, L, C)``.

    ``prefix`` names the projection weights (``{prefix}.to_q.weight`` and so on);
    ``qkv_bias=False`` projects without Q/K/V biases.
    """
    query, key, value = (
        linear(
            tokens,
            weights[f"{prefix}.to_{name}.weight"],
            weights[f"{prefix}.to_{name}.bias"] if qkv_bias else None,
            mx,
        )
        for name in ("q", "k", "v")
    )
    if flash_eligible(query, key, heads, mx, disable_env=_NAX_DISABLE_ENV):
        merged = flash_attention(
            query, key, value, heads=heads, scale=scale, disable_env=_NAX_DISABLE_ENV, mx=mx
        )
    else:
        batch, length, channels = (int(n) for n in query.shape)

        def split(array: Array) -> Array:
            """Split projected tokens into attention heads."""
            return mx.transpose(
                mx.reshape(array, (batch, length, heads, channels // heads)), (0, 2, 1, 3)
            )

        attended = mx.fast.scaled_dot_product_attention(
            split(query), split(key), split(value), scale=scale
        )
        merged = mx.reshape(mx.transpose(attended, (0, 2, 1, 3)), (batch, length, channels))
    if include_fc:
        merged = linear(
            merged, weights[f"{prefix}.out_proj.weight"], weights[f"{prefix}.out_proj.bias"], mx
        )
    return merged


def attention(query: Array, key: Array, value: Array, *, scale: float, mx: MlxRuntime) -> Array:
    """MLX fused attention on ``(B, H, L, D)`` heads (the ``AttentionArithmetic`` surface)."""
    return mx.fast.scaled_dot_product_attention(query, key, value, scale=scale)


def attention_projection(array: Array, weight: Array, bias: Array, mx: MlxRuntime) -> Array:
    """Attention output projection; the same FP32 matmul as ``linear``."""
    return linear(array, weight, bias, mx)
