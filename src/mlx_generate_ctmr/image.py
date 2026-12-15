"""Image-only NV-Generate rflow inference with modality classifier-free guidance."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._arrays import Float64Array, RealArray
    from mlx_generate_ctmr._types import (
        Array,
        HostArray,
        IntArray,
        RflowConstructor,
        VaeConstructor,
    )

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from mlx_generate_ctmr import fast_fp16, fast_fp32
from mlx_generate_ctmr.condition import SPACING_SCALE, modality_class_labels
from mlx_generate_ctmr.configurations import Configuration, ModelConfiguration, get_configuration
from mlx_generate_ctmr.decode import Z_SCALE, sliding_window_decode_ncdhw
from mlx_generate_ctmr.from_mask import require_scale_factor
from mlx_generate_ctmr.precision import unet_arithmetic, vae_arithmetic
from mlx_generate_ctmr.rflow import init_latent_ncdhw, sample_rflow, set_timesteps_rflow
from mlx_generate_ctmr.unet import denoise_unet_ncdhw
from mlx_generate_ctmr.unet_common import int_sequence

IMAGE_ROI = (80, 80, 80)
IMAGE_OVERLAP = 0.4


@dataclass(frozen=True, slots=True)
class ImageArrays:
    """In-memory image-only outputs.

    ``latent`` is the sampled latent before scale-factor division and ``decoded`` the
    VAE output ``(1, 1, D, H, W)`` in the decoder's normalized range. ``image`` is the
    int16 volume of the same shape (CT in HU, MR in arbitrary units; see
    ``output_intensities``). ``affine`` is the float64 4x4 diagonal matrix built
    from ``spacing_mm`` (no rotation or origin). ``stage_timings_s`` is seconds.
    """

    latent: Array
    decoded: Array
    image: IntArray
    affine: Float64Array
    stage_timings_s: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class ImageLatent:
    """Evaluated diffusion output and decoder metadata, with no network ownership."""

    latent: Array
    scale_factor: float
    configuration: str
    affine: Float64Array
    rflow_seconds: float


def output_intensities(decoded: HostArray, *, configuration: str = "ct") -> IntArray:
    """Convert decoded VAE output to the int16 image the upstream image-only path writes.

    CT: ``clip(x * 2000 - 1000, -1000, 1000)`` HU. MR and MR-Brain:
    ``max(x * 1000, 0)`` in arbitrary units, with no upper clip, so extreme values
    can exceed the int16 range just as they do upstream. The float result is
    truncated to int16.

    Raises:
        ValueError: If ``decoded`` contains NaN or infinity.
    """
    config = get_configuration(configuration)
    data = np.asarray(decoded, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("decoded image must be finite")
    if config.name is Configuration.CT:
        scaled = np.clip(data * 2000.0 - 1000.0, -1000.0, 1000.0)
    else:
        scaled = np.clip(data * 1000.0, 0.0, None)
    return scaled.astype(np.int16)


def image_spacing_tensor(spacing_mm: Sequence[float] | RealArray, *, mx: MlxRuntime) -> Array:
    """Return ``spacing_mm * 100`` rounded through FP16, as a ``(1, 3)`` float32 array.

    The upstream image-only path casts the scaled spacing to half precision before
    the network sees it; this reproduces that rounding.

    Raises:
        ValueError: If there are not three positive, finite values whose scaled
            values are at most the largest finite FP16 value.

    Values small enough to underflow may round to zero in FP16.
    """
    if len(spacing_mm) != 3:
        raise ValueError("spacing_mm must have three values")
    scaled = np.asarray([spacing_mm], dtype=np.float64) * SPACING_SCALE
    if (
        not np.isfinite(scaled).all()
        or np.any(scaled <= 0)
        or np.any(scaled > np.finfo(np.float16).max)
    ):
        raise ValueError("scaled spacing must be positive, finite and representable in FP16")
    # FP64 -> FP16 directly, as in torch.from_numpy(...).half(); rounding first
    # through FP32 changes values immediately beside a half-precision midpoint.
    return mx.array(scaled.astype(np.float16).astype(np.float32), dtype=mx.float32)


def guided_velocity(
    state: Array,
    timestep: float,
    *,
    class_labels: Array,
    spacing: Array,
    weights: Mapping[str, Array],
    constructor: RflowConstructor,
    mx: MlxRuntime,
    guidance_scale: float,
    guidance_execution: str = "batched",
) -> Array:
    """Velocity for one sampler step, with modality classifier-free guidance.

    With ``guidance_scale == 0`` this is a single conditional pass. Otherwise the
    default batch is doubled with the unconditional copy labeled class 0 (spacing and time
    are identical for both), and the result is
    ``unconditional + guidance_scale * (conditional - unconditional)``. Selecting
    ``guidance_execution="sequential"`` evaluates the conditional and unconditional
    passes separately, reducing activation residency while keeping this combine order.
    """
    if guidance_execution not in ("batched", "sequential"):
        raise ValueError("guidance_execution must be 'batched' or 'sequential'")
    t = mx.full((int(state.shape[0]),), float(timestep), dtype=mx.float32)
    if guidance_scale == 0.0:
        return denoise_unet_ncdhw(
            state,
            t,
            class_labels,
            spacing,
            weights,
            constructor=constructor,
            mx=mx,
        )[1]
    if guidance_execution == "sequential":
        conditional = denoise_unet_ncdhw(
            state, t, class_labels, spacing, weights, constructor=constructor, mx=mx,
        )[1]
        mx.eval(conditional)
        unconditional = denoise_unet_ncdhw(
            state, t, mx.zeros_like(class_labels), spacing, weights,
            constructor=constructor, mx=mx,
        )[1]
        mx.eval(unconditional)
        return unconditional + guidance_scale * (conditional - unconditional)
    batch = int(state.shape[0])
    classes = mx.concatenate([class_labels, mx.zeros_like(class_labels)])
    _, velocity = denoise_unet_ncdhw(
        mx.concatenate([state, state]),
        mx.concatenate([t, t]),
        classes,
        mx.concatenate([spacing, spacing]),
        weights,
        constructor=constructor,
        mx=mx,
    )
    conditional, unconditional = velocity[:batch], velocity[batch:]
    return unconditional + guidance_scale * (conditional - unconditional)


def _prepare_latent(
    output_size: Sequence[int],
    *,
    constructor: RflowConstructor,
    mx: MlxRuntime,
    seed: int | None,
    latent: Array | None,
) -> Array:
    """Validate the requested output size and prepare initial diffusion noise."""
    values = tuple(output_size)
    divisor = Z_SCALE * 2 ** (len(constructor["num_channels"]) - 1)
    if len(values) != 3 or any(
        isinstance(v, bool) or not isinstance(cast(object, v), int) or v <= 0 or v % divisor
        for v in values
    ):
        raise ValueError(f"output_size must be three positive multiples of {divisor}")
    shape = (1, int(constructor["in_channels"]), *(v // Z_SCALE for v in values))
    if latent is not None:
        if tuple(latent.shape) != shape:
            raise ValueError(f"image-only latent shape {tuple(latent.shape)} != {shape}")
        return latent
    if isinstance(cast(object, seed), bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer when latent is omitted")
    return init_latent_ncdhw(shape, seed=seed, mx=mx)


def sample_image_ncdhw(
    output_size: Sequence[int],
    spacing_mm: Sequence[float] | RealArray,
    *,
    unet_weights: Mapping[str, Array],
    vae_weights: Mapping[str, Array],
    unet_constructor: RflowConstructor,
    vae_constructor: VaeConstructor,
    mx: MlxRuntime,
    scale_factor: float,
    configuration: str = "ct",
    modality: str | int | None = None,
    guidance_scale: float | None = None,
    guidance_execution: str = "batched",
    seed: int | None = None,
    latent: Array | None = None,
    num_inference_steps: int = 30,
    roi: Sequence[int] = IMAGE_ROI,
    overlap: float = IMAGE_OVERLAP,
) -> ImageArrays:
    """Sample an image from noise (no ControlNet, mask or CT-specific QC).

    ``output_size`` is the output volume shape in voxels (array axes D, H, W); each
    value must be a positive multiple of ``4 * 2**(len(num_channels) - 1)`` from
    ``unet_constructor`` (32 for the production constructor). ``spacing_mm`` is the voxel size in mm
    along the same axes and is fed to the network as ``spacing * 100`` rounded
    through FP16. The latent is ``(1, in_channels, D/4, H/4, W/4)``. Provide a
    non-negative ``seed`` (seeds MLX's global RNG) or a ready ``latent``.
    ``guidance_scale=None`` uses the configuration default; ``modality=None`` the
    configuration's default modality. ``scale_factor`` is the UNet checkpoint's
    latent scale. ``roi``/``overlap`` set the VAE decode window in latent voxels.

    Raises:
        ValueError: If a size, seed, latent, scale or guidance value is invalid.
        InvalidInputError: If the configuration or modality is unsupported.
    """
    sampled = sample_image_latent_ncdhw(
        output_size, spacing_mm, unet_weights=unet_weights,
        unet_constructor=unet_constructor, mx=mx, scale_factor=scale_factor,
        configuration=configuration, modality=modality, guidance_scale=guidance_scale,
        guidance_execution=guidance_execution,
        seed=seed, latent=latent, num_inference_steps=num_inference_steps,
    )
    return decode_image_latent_ncdhw(
        sampled, vae_weights=vae_weights, vae_constructor=vae_constructor,
        mx=mx, roi=roi, overlap=overlap,
    )


def sample_image_latent_ncdhw(
    output_size: Sequence[int],
    spacing_mm: Sequence[float] | RealArray,
    *,
    unet_weights: Mapping[str, Array],
    unet_constructor: RflowConstructor,
    mx: MlxRuntime,
    scale_factor: float,
    configuration: str = "ct",
    modality: str | int | None = None,
    guidance_scale: float | None = None,
    guidance_execution: str = "batched",
    seed: int | None = None,
    latent: Array | None = None,
    num_inference_steps: int = 30,
) -> ImageLatent:
    """Materialize the final image latent without loading or retaining a VAE."""
    config = get_configuration(configuration)
    factor = require_scale_factor(scale_factor)
    guidance = guidance_scale_value(config, guidance_scale)
    if guidance_execution not in ("batched", "sequential"):
        raise ValueError("guidance_execution must be 'batched' or 'sequential'")
    hidden = _prepare_latent(
        output_size, constructor=unet_constructor, mx=mx, seed=seed, latent=latent
    )
    classes = modality_class_labels(mx=mx, configuration=configuration, modality=modality)
    spacing = image_spacing_tensor(spacing_mm, mx=mx)
    timesteps, _ = set_timesteps_rflow(
        num_inference_steps=num_inference_steps,
        input_img_size_numel=math.prod(hidden.shape[2:]),
    )

    batch = int(hidden.shape[0])
    step_batch = batch if guidance == 0.0 or guidance_execution == "sequential" else 2 * batch
    arith = unet_arithmetic()
    use_compile = (arith is fast_fp32 or arith is fast_fp16) and fast_fp32.unet_fits_single_slab(
        batch=step_batch,
        spatial=(int(hidden.shape[2]), int(hidden.shape[3]), int(hidden.shape[4])),
        in_channels=int(unet_constructor["in_channels"]),
        channels=int_sequence(unet_constructor["num_channels"], name="num_channels"),
        exact=arith is fast_fp32,
    )

    def _single_pass(state: Array, t: Array, cls: Array) -> Array:
        return denoise_unet_ncdhw(
            state,
            t,
            cls,
            spacing,
            unet_weights,
            constructor=unet_constructor,
            mx=mx,
        )[1]

    def _batched_guided(state: Array, t: Array) -> Array:
        t_pair = mx.concatenate([t, t])
        cls_pair = mx.concatenate([classes, mx.zeros_like(classes)])
        sp_pair = mx.concatenate([spacing, spacing])
        _, out = denoise_unet_ncdhw(
            mx.concatenate([state, state]),
            t_pair,
            cls_pair,
            sp_pair,
            unet_weights,
            constructor=unet_constructor,
            mx=mx,
        )
        conditional, unconditional = out[:batch], out[batch:]
        return unconditional + guidance * (conditional - unconditional)

    if guidance == 0.0:
        def _unguided(state: Array, t: Array) -> Array:
            return _single_pass(state, t, classes)

        step_fn = mx.compile(_unguided) if use_compile else _unguided

        def velocity(state: Array, timestep: float) -> Array:
            """Compute unguided image diffusion velocity for one timestep."""
            t = mx.full((batch,), float(timestep), dtype=mx.float32)
            return step_fn(state, t)

    elif guidance_execution == "sequential":
        pass_fn = mx.compile(_single_pass) if use_compile else _single_pass
        uncond_classes = mx.zeros_like(classes)

        def velocity(state: Array, timestep: float) -> Array:
            """Compute sequential guided image diffusion velocity for one timestep."""
            t = mx.full((batch,), float(timestep), dtype=mx.float32)
            conditional = pass_fn(state, t, classes)
            mx.eval(conditional)
            unconditional = pass_fn(state, t, uncond_classes)
            mx.eval(unconditional)
            return unconditional + guidance * (conditional - unconditional)

    else:
        step_fn = mx.compile(_batched_guided) if use_compile else _batched_guided

        def velocity(state: Array, timestep: float) -> Array:
            """Compute batched guided image diffusion velocity for one timestep."""
            t = mx.full((batch,), float(timestep), dtype=mx.float32)
            return step_fn(state, t)

    started = time.perf_counter()
    final = sample_rflow(hidden, velocity, timesteps, mx=mx)
    rflow_s = time.perf_counter() - started
    mx.eval(final)
    return ImageLatent(
        latent=final, scale_factor=factor, configuration=configuration,
        affine=np.diag((*map(float, spacing_mm), 1.0)), rflow_seconds=rflow_s,
    )


def decode_image_latent_ncdhw(
    sampled: ImageLatent,
    *,
    vae_weights: Mapping[str, Array],
    vae_constructor: VaeConstructor,
    mx: MlxRuntime,
    roi: Sequence[int] = IMAGE_ROI,
    overlap: float = IMAGE_OVERLAP,
) -> ImageArrays:
    """Decode an evaluated image latent and restore its specified intensity units."""
    decode_started = time.perf_counter()
    decoded = sliding_window_decode_ncdhw(
        sampled.latent,
        vae_weights,
        constructor=vae_constructor,
        mx=mx,
        scale_factor=sampled.scale_factor,
        roi=roi,
        overlap=overlap,
        arithmetic=vae_arithmetic(),
    )
    mx.eval(decoded)
    image = output_intensities(
        np.asarray(decoded, dtype=np.float32), configuration=sampled.configuration
    )
    return ImageArrays(
        latent=sampled.latent,
        decoded=decoded,
        image=image,
        affine=sampled.affine,
        stage_timings_s={
            "rflow_unet": sampled.rflow_seconds,
            "vae_decode": time.perf_counter() - decode_started,
        },
    )


def guidance_scale_value(config: ModelConfiguration, value: float | None) -> float:
    """Return ``value`` if given, else the configuration's default guidance scale.

    Raises:
        ValueError: If ``value`` is not a finite, non-negative number.
    """
    if value is None:
        return config.guidance_scale
    if (
        isinstance(cast(object, value), bool)
        or not isinstance(cast(object, value), int | float)
        or not math.isfinite(value)
    ):
        raise ValueError("guidance_scale must be finite and non-negative")
    if value < 0:
        raise ValueError("guidance_scale must be finite and non-negative")
    return float(value)
