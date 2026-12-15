"""Sliding-window VAE decode for from-mask CT. No MLX import at module load."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime
    from medmlx_core.volume_workspace import FloatArray, SlabSink
    from numpy.typing import NDArray

    from mlx_generate_ctmr._types import Array, HostArray, VaeArithmetic, VaeConstructor

import math
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache

import numpy as np
from medmlx_core import ops
from medmlx_core.layout import require_ncdhw

from mlx_generate_ctmr import fast_fp16, fast_fp32
from mlx_generate_ctmr.maisi_mlx_weights import MASK_AUTOENCODER_SCALE_FACTOR
from mlx_generate_ctmr.vae import decode_vae_ncdhw

# Window sizes are in latent voxels (D, H, W); the decoder output is Z_SCALE times
# larger along each axis.
DEFAULT_ROI_SIZE: tuple[int, int, int] = (48, 48, 64)
DEFAULT_OVERLAP = 0.6666
DEFAULT_SIGMA_SCALE = 0.125
DEFAULT_MODE = "gaussian"
DEFAULT_LABEL_CHANNEL_CHUNK = 16
Z_SCALE = 4


def fits_one_window(latent: Sequence[int], roi: Sequence[int]) -> bool:
    """Whether a latent is decoded in one pass instead of tiled.

    NV-Generate's ``dynamic_infer`` (``scripts/utils.py``) compares voxel counts,
    not axes: the 64x64x32 latent of a 256x256x128 CT decodes in one pass against
    the 48x48x64 window although two of its axes exceed it.
    """
    return math.prod(latent) <= math.prod(roi)


def scan_interval(
    image_size: Sequence[int],
    roi: Sequence[int],
    overlap: float,
) -> tuple[int, int, int]:
    """``int(roi * (1-overlap))``, or 1 if 0; ``roi`` when it equals that axis."""

    patch = _check_roi(roi)
    _check_overlap(overlap)
    spatial = _spatial3(image_size, name="image_size")
    interval: list[int] = []
    for size, window in zip(spatial, patch, strict=True):
        if window == size:
            interval.append(window)
            continue
        step = int(window * (1.0 - float(overlap)))
        interval.append(step if step > 0 else 1)
    return interval[0], interval[1], interval[2]


def gaussian_importance_ncdhw(
    roi: Sequence[int],
    *,
    mx: MlxRuntime,
    sigma_scale: float = DEFAULT_SIGMA_SCALE,
) -> Array:
    """1-D Gaussians, outer product, floor ``1e-3``. Shape ``[1, 1, D, H, W]``."""

    windows = _check_roi(roi)
    if float(sigma_scale) <= 0.0:
        raise ValueError(f"sigma_scale must be > 0; got {sigma_scale}")
    from medmlx_core.sliding_window import compute_importance_map

    importance = compute_importance_map(
        windows, mode="gaussian", sigma_scale=float(sigma_scale), dtype=np.float32
    )
    return mx.array(importance[None, None], dtype=mx.float32)


def _decoded_label_mlx_sink(
    output: NDArray[np.int32], lookup_np: NDArray[np.int32], invalid_label: int
) -> Callable[[int, int, Array], None]:
    """Remap reduced uint16 class-index slabs from Metal directly into int32 host labels."""

    def write(image: int, first: int, slab: Array) -> None:
        indices = np.asarray(slab, dtype=np.uint16)
        if np.any(indices == invalid_label):
            raise ValueError("invalid count or non-finite logit during mask label reduction")
        output[image, 0, first : first + indices.shape[0]] = lookup_np[indices]

    return write


def _scale_slices(parts: Sequence[slice], z_scale: int) -> tuple[slice, ...]:
    """Map half-open latent cell intervals to their decoded voxels."""
    return tuple(slice(s.start * z_scale, s.stop * z_scale) for s in parts)


def _check_channel_chunk_size(channel_chunk_size: int | None) -> None:
    """Validate optional channel-chunk size for label slab accumulation."""
    if channel_chunk_size is not None and (
        type(channel_chunk_size) is not int or channel_chunk_size < 1
    ):
        raise ValueError(
            f"channel_chunk_size must be a positive integer or None; got {channel_chunk_size!r}"
        )


def _run_sliding_window_accumulate(
    latent: Array,
    predict: Callable[[Array], Array],
    *,
    mx: MlxRuntime,
    roi: Sequence[int],
    overlap: float,
    sigma_scale: float,
    mode: str,
    z_scale: int,
    make_output: Callable[[int, int, tuple[int, ...]], tuple[SlabSink, object]],
) -> object:
    from medmlx_core.sliding_window import MlxSlabAccumulator, dense_patch_slices

    require_ncdhw(latent, name="sliding-window latent")
    if mode != DEFAULT_MODE:
        raise ValueError(f"from-mask dest mode is {DEFAULT_MODE!r}; got {mode!r}")
    if int(z_scale) != Z_SCALE:
        raise ValueError(f"image VAE dest z_scale is {Z_SCALE}; got {z_scale}")
    roi_size = _check_roi(roi)
    _check_overlap(overlap)
    padded, pads = _pad_latent_to_roi(latent, roi_size, mx)
    spatial = (int(padded.shape[2]), int(padded.shape[3]), int(padded.shape[4]))
    interval = scan_interval(spatial, roi_size, overlap)
    windows = dense_patch_slices(spatial, roi_size, interval)
    weights = gaussian_importance_ncdhw(roi_size, mx=mx, sigma_scale=sigma_scale)
    crop = tuple(
        slice(before, size - after) for size, (before, after) in zip(spatial, pads, strict=True)
    )
    out_dims = tuple(int(size) * z_scale for size in latent.shape[2:])
    result_obj: object = None
    slab: MlxSlabAccumulator | None = None
    try:
        for window in windows:
            pred = predict(padded[(slice(None), slice(None), *window)])
            require_ncdhw(pred, name="sliding-window prediction")
            _require_output_scale(pred, roi_size, z_scale)
            if slab is None:
                n, c = int(pred.shape[0]), int(pred.shape[1])
                host_sink, result_obj = make_output(n, c, out_dims)
                slab = MlxSlabAccumulator(
                    spatial,
                    roi_size,
                    crop,
                    n * c * z_scale**3,
                    weights[0, 0],
                    host_sink,
                )
            blocks = _decoded_blocks(pred, roi_size, z_scale, mx)
            channels = mx.reshape(mx.transpose(blocks, (0, 1, 3, 5, 7, 2, 4, 6)), (-1, *roi_size))
            del blocks
            weighted = channels * weights[0, 0]
            # Drop the window's references before evaluating the accumulator
            # so MLX can reuse each buffer as its last consumer runs.
            del channels, pred
            slab.add(0, window, weighted)
            del weighted
        if slab is None or result_obj is None:
            raise ValueError("sliding window produced no patches")
        slab.finish()
    finally:
        if slab is not None:
            slab.close()
    return result_obj


def _run_sliding_window_labels(
    latent: Array,
    predict: Callable[[Array], Array],
    *,
    lookup_np: NDArray[np.int32],
    mx: MlxRuntime,
    roi: Sequence[int],
    overlap: float,
    sigma_scale: float,
    mode: str,
    z_scale: int,
    channel_chunk_size: int | None,
) -> NDArray[np.int32]:
    """Blend overlapping decoded logit windows and reduce to canonical int32 labels.

    When ``channel_chunk_size`` is set, the FP32 blending ring lives in
    ``MlxSlabAccumulator``'s file-backed workspace and weighting plus Metal
    label reduction stream ``channel_chunk_size`` channels at a time so 125-class
    mask decode never allocates a monolithic 5.9 GiB ring or 4.4 GiB weighted copy.
    """
    from medmlx_core.sliding_window import INVALID_LABEL, MlxSlabAccumulator, dense_patch_slices

    require_ncdhw(latent, name="sliding-window latent")
    if mode != DEFAULT_MODE:
        raise ValueError(f"from-mask dest mode is {DEFAULT_MODE!r}; got {mode!r}")
    if int(z_scale) != Z_SCALE:
        raise ValueError(f"image VAE dest z_scale is {Z_SCALE}; got {z_scale}")
    _check_channel_chunk_size(channel_chunk_size)
    roi_size = _check_roi(roi)
    _check_overlap(overlap)
    num_classes = len(lookup_np)
    if num_classes < 1 or num_classes >= INVALID_LABEL:
        raise ValueError(
            f"label decode supports 1..{INVALID_LABEL - 1} classes; got {num_classes}"
        )
    padded, pads = _pad_latent_to_roi(latent, roi_size, mx)
    spatial = (int(padded.shape[2]), int(padded.shape[3]), int(padded.shape[4]))
    interval = scan_interval(spatial, roi_size, overlap)
    windows = dense_patch_slices(spatial, roi_size, interval)
    weights = gaussian_importance_ncdhw(roi_size, mx=mx, sigma_scale=sigma_scale)
    # Preserve NCDHW logits and expand only the shared Gaussian.
    for axis in (2, 3, 4):
        weights = mx.repeat(weights, z_scale, axis=axis)
    importance = weights[0, 0]
    crop = tuple(
        slice(before, size - after) for size, (before, after) in zip(spatial, pads, strict=True)
    )
    out_dims = tuple(int(size) * z_scale for size in latent.shape[2:])
    batch = int(padded.shape[0])
    output = np.empty((batch, 1, *out_dims), dtype=np.int32)
    write_labels = _decoded_label_mlx_sink(output, lookup_np, INVALID_LABEL)
    label_ids = mx.arange(num_classes, dtype=mx.uint16)
    slab: MlxSlabAccumulator | None = None
    try:
        for image in range(batch):
            for window in windows:
                pred = predict(padded[(slice(image, image + 1), slice(None), *window)])
                require_ncdhw(pred, name="sliding-window prediction")
                _require_output_scale(pred, roi_size, z_scale)
                c = int(pred.shape[1])
                if c != num_classes:
                    raise ValueError(
                        f"mask decode logits must have {num_classes} channels; got {c}"
                    )
                if slab is None:
                    slab = MlxSlabAccumulator(
                        tuple(v * z_scale for v in spatial),
                        tuple(v * z_scale for v in roi_size),
                        _scale_slices(crop, z_scale),
                        c,
                        importance,
                        mlx_sink=write_labels,
                        label_ids=label_ids,
                        channel_chunk_size=channel_chunk_size,
                    )
                scaled_window = _scale_slices(window, z_scale)
                # Use mx.squeeze (zero-copy view) rather than pred[0], which in MLX 0.32
                # materializes a second 4.4 GiB buffer on the first channel-chunk slice.
                logits_cdhw = mx.squeeze(pred, axis=0)
                del pred
                slab.add(image, scaled_window, logits_cdhw, apply_importance=True)
                del logits_cdhw
        if slab is None:
            raise ValueError("sliding window produced no patches")
        slab.finish()
    finally:
        if slab is not None:
            slab.close()
    return output


def sliding_window_ncdhw(
    latent: Array,
    predict: Callable[[Array], Array],
    *,
    mx: MlxRuntime,
    roi: Sequence[int] = DEFAULT_ROI_SIZE,
    overlap: float = DEFAULT_OVERLAP,
    sigma_scale: float = DEFAULT_SIGMA_SCALE,
    mode: str = DEFAULT_MODE,
    z_scale: int = Z_SCALE,
) -> Array:
    """Apply ``predict`` to overlapping latent windows and blend with a Gaussian weight."""
    holder: list[NDArray[np.float32]] = []

    def make_logits(
        n: int, c: int, out_dims: tuple[int, ...]
    ) -> tuple[SlabSink, NDArray[np.float32]]:
        arr = np.empty((n, c, *out_dims), dtype=np.float32)
        holder.append(arr)
        return _decoded_slab_sink(arr, z_scale), arr

    _run_sliding_window_accumulate(
        latent,
        predict,
        mx=mx,
        roi=roi,
        overlap=overlap,
        sigma_scale=sigma_scale,
        mode=mode,
        z_scale=z_scale,
        make_output=make_logits,
    )
    decoded = mx.array(holder[0])
    mx.eval(decoded)
    return decoded


def _decoded_slab_sink(output: NDArray[np.float32], scale: int) -> SlabSink:
    """Write finalized latent planes directly to the cropped NCDHW host volume."""
    n, c, d, h, w = output.shape
    grid = output.reshape(n, c, d // scale, scale, h // scale, scale, w // scale, scale)

    def write(_image: int, first: int, values: FloatArray) -> None:
        _, depth, height, width = values.shape
        blocks = values.reshape(n, c, scale, scale, scale, depth, height, width)
        grid[:, :, first:first + depth] = blocks.transpose(0, 1, 5, 2, 6, 3, 7, 4)

    return write


def sliding_window_decode_ncdhw(
    latent: Array,
    weights: Mapping[str, Array],
    *,
    constructor: VaeConstructor,
    mx: MlxRuntime,
    roi: Sequence[int] = DEFAULT_ROI_SIZE,
    overlap: float = DEFAULT_OVERLAP,
    sigma_scale: float = DEFAULT_SIGMA_SCALE,
    mode: str = DEFAULT_MODE,
    scale_factor: float | None = None,
    arithmetic: VaeArithmetic = ops,
) -> Array:
    """Decode latents with the VAE, tiling with a sliding window when they are large.

    If ``scale_factor`` is given the latent is divided by it first; with ``None``
    the latent is assumed to be unscaled already. There is no default scale factor:
    it must come from the UNet checkpoint. A latent no larger than ``roi`` (by
    voxel count) is decoded in one pass; otherwise windows are clamped to the latent
    size and blended by ``sliding_window_ncdhw``. Returns an evaluated decoded
    array. The production constructor yields ``(N, C_out, 4D, 4H, 4W)``; tiled
    decoding requires this 4x scale, while a direct decode uses the supplied
    constructor's expansion without checking the output scale.

    The direct one-pass branch validates ``roi`` but does not inspect ``overlap``,
    ``sigma_scale`` or ``mode``; those options are validated only when tiling.

    Raises:
        ValueError: If ``scale_factor`` is zero or non-finite, or the window
            arguments are invalid.
    """

    require_ncdhw(latent, name="vae latent")
    roi_size = _check_roi(roi)
    scaled = _maybe_scale_latent(latent, scale_factor, mx)

    def _decode_window(window: Array) -> Array:
        """Decode one latent window with the selected VAE settings."""
        _post_quant, decoded = decode_vae_ncdhw(
            window, weights, constructor=constructor, mx=mx, arithmetic=arithmetic
        )
        return decoded

    # fast_fp32/fast_fp16 run internal mx.eval boundaries to cap full-res memory;
    # pure ops/source_vae do not.
    decode_fn = (
        _decode_window
        if arithmetic is fast_fp32 or arithmetic is fast_fp16
        else mx.compile(_decode_window)
    )

    spatial = (int(scaled.shape[2]), int(scaled.shape[3]), int(scaled.shape[4]))
    if fits_one_window(spatial, roi_size):
        decoded = decode_fn(scaled)
        mx.eval(decoded)
        return decoded
    adjusted = tuple(min(window, size) for window, size in zip(roi_size, spatial, strict=True))
    return sliding_window_ncdhw(
        scaled,
        decode_fn,
        mx=mx,
        roi=adjusted,
        overlap=overlap,
        sigma_scale=sigma_scale,
        mode=mode,
        z_scale=Z_SCALE,
    )


def sliding_window_decode_labels_ncdhw(
    latent: Array,
    weights: Mapping[str, Array],
    *,
    label_id_map: HostArray,
    constructor: VaeConstructor,
    mx: MlxRuntime,
    roi: Sequence[int] = DEFAULT_ROI_SIZE,
    overlap: float = DEFAULT_OVERLAP,
    sigma_scale: float = DEFAULT_SIGMA_SCALE,
    mode: str = DEFAULT_MODE,
    scale_factor: float | None = None,
    arithmetic: VaeArithmetic = ops,
    channel_chunk_size: int | None = DEFAULT_LABEL_CHANNEL_CHUNK,
) -> Array:
    """Decode latents directly to canonical int32 labels slab-by-slab without full logits.

    ``channel_chunk_size`` defaults to ``DEFAULT_LABEL_CHANNEL_CHUNK`` (16) so
    tiled 125-class blending keeps the score ring in a file-backed workspace and
    reduces on Metal one channel chunk at a time; pass ``None`` for a monolithic
    Metal score ring.
    """
    require_ncdhw(latent, name="vae latent")
    roi_size = _check_roi(roi)
    _check_channel_chunk_size(channel_chunk_size)
    scaled = _maybe_scale_latent(latent, scale_factor, mx)
    lookup_np = np.asarray(label_id_map, dtype=np.int32)
    lookup_mx = mx.array(lookup_np, dtype=mx.int32)

    def _decode_window(window: Array) -> Array:
        _post_quant, decoded = decode_vae_ncdhw(
            window, weights, constructor=constructor, mx=mx, arithmetic=arithmetic
        )
        return decoded

    decode_fn = (
        _decode_window
        if arithmetic is fast_fp32 or arithmetic is fast_fp16
        else mx.compile(_decode_window)
    )
    spatial = (int(scaled.shape[2]), int(scaled.shape[3]), int(scaled.shape[4]))
    if fits_one_window(spatial, roi_size):
        decoded = decode_fn(scaled)
        if int(decoded.shape[1]) != len(lookup_np):
            raise ValueError(
                f"mask decode logits must have {len(lookup_np)} channels; "
                f"got {int(decoded.shape[1])}"
            )
        indices = mx.argmax(decoded.astype(mx.float32), axis=1, keepdims=True)
        labels = lookup_mx[indices]
        mx.eval(labels)
        return labels
    adjusted = tuple(min(window, size) for window, size in zip(roi_size, spatial, strict=True))
    host_labels = _run_sliding_window_labels(
        scaled,
        decode_fn,
        lookup_np=lookup_np,
        mx=mx,
        roi=adjusted,
        overlap=overlap,
        sigma_scale=sigma_scale,
        mode=mode,
        z_scale=Z_SCALE,
        channel_chunk_size=channel_chunk_size,
    )
    labels = mx.array(host_labels, dtype=mx.int32)
    mx.eval(labels)
    return labels


@lru_cache(maxsize=2)
def _compiled_to_hu(mx: MlxRuntime) -> Callable[[Array, Array], Array]:
    """Compile the Hounsfield-unit clip, rescale, and background mask."""

    def _hu(image: Array, label: Array) -> Array:
        clipped = mx.clip(image, 0.0, 1.0)
        hu = clipped * 2000.0 - 1000.0
        return mx.where(label == 0, mx.array(-1000.0, dtype=mx.float32), hu)

    return mx.compile(_hu)


def to_hu_ncdhw(image: Array, label: Array, mx: MlxRuntime) -> Array:
    """Map decoded intensities to float32 Hounsfield units.

    ``image`` is ``(N, 1, D, H, W)`` in the decoder's normalized range; it is
    clipped to [0, 1] and mapped linearly to [-1000, 1000] HU. Voxels where
    ``label == 0`` (background) are set to -1000 HU.
    """

    require_ncdhw(image, name="hu image")
    return _compiled_to_hu(mx)(image, label)


def _maybe_scale_latent(latent: Array, scale_factor: float | None, mx: MlxRuntime) -> Array:
    # If the caller omits the scale, keep the latent as-is. Do not invent the
    # mask-AE scale factor 1.0055984258651733 here.
    """Apply the optional inverse latent scale before decoding."""
    if scale_factor is None:
        return latent
    value = float(scale_factor)
    if not math.isfinite(value) or value == 0.0:
        raise ValueError(
            "scale_factor must be a finite non-zero caller value; "
            f"refuse to invent {MASK_AUTOENCODER_SCALE_FACTOR}; got {scale_factor!r}"
        )
    return latent / mx.array(value, dtype=mx.float32)


def _pad_latent_to_roi(
    latent: Array, roi: tuple[int, int, int], mx: MlxRuntime
) -> tuple[Array, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]:
    """Zero-pad the spatial axes of an NCDHW latent up to the ROI window.

    Axes already at least as large as the window are untouched. The extra voxels
    are split with the smaller half in front. Returns the latent and the
    (before, after) latent-voxel pads for cropping finalized output slabs.
    """
    pads: list[tuple[int, int]] = []
    for axis, window in enumerate(roi):
        size = int(latent.shape[axis + 2])
        extra = max(window - size, 0)
        before = extra // 2
        pads.append((before, extra - before))
    pad_d, pad_h, pad_w = pads[0], pads[1], pads[2]
    if any(before or after for before, after in (pad_d, pad_h, pad_w)):
        latent = mx.pad(latent, [(0, 0), (0, 0), pad_d, pad_h, pad_w])
    return latent, (pad_d, pad_h, pad_w)


def _decoded_blocks(array: Array, grid: tuple[int, int, int], scale: int, mx: MlxRuntime) -> Array:
    """Expose the decoded voxels belonging to each latent cell for broadcasting."""
    d, h, w = grid
    return mx.reshape(array, (*array.shape[:2], d, scale, h, scale, w, scale))


def _require_output_scale(pred: Array, roi: tuple[int, int, int], z_scale: int) -> None:
    """Validate that a decoded window matches the configured spatial scale."""
    expected = tuple(window * z_scale for window in roi)
    got = (int(pred.shape[2]), int(pred.shape[3]), int(pred.shape[4]))
    if got != expected:
        raise ValueError(f"decoder output spatial {got} is not {z_scale}x latent ROI {roi}")


def _check_roi(roi: Sequence[int]) -> tuple[int, int, int]:
    """Validate and return a three-axis decoder ROI."""
    if len(roi) != 3:
        raise ValueError(f"roi must be three positive ints; got {tuple(roi)}")
    windows = (int(roi[0]), int(roi[1]), int(roi[2]))
    if any(window < 1 for window in windows):
        raise ValueError(f"roi must be three positive ints; got {windows}")
    return windows


def _check_overlap(overlap: float) -> None:
    """Validate the decoder window overlap fraction."""
    value = float(overlap)
    if not 0.0 <= value < 1.0:
        raise ValueError(f"overlap must be >= 0 and < 1; got {overlap}")


def _spatial3(values: Sequence[int], *, name: str) -> tuple[int, int, int]:
    """Convert a three-element spatial sequence to an integer tuple."""
    if len(values) != 3:
        raise ValueError(f"{name} must have 3 spatial axes; got {tuple(values)}")
    spatial = (int(values[0]), int(values[1]), int(values[2]))
    if any(size < 1 for size in spatial):
        raise ValueError(f"{name} must be positive; got {spatial}")
    return spatial
