"""Native MAISI MRI sampling and source controls."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array, RflowConstructor

import math
from collections.abc import Mapping, Sequence

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.layout import require_ncdhw
from numpy.typing import NDArray

from mlx_generate_ctmr.image import guided_velocity
from mlx_generate_ctmr.maisi_mlx_from_mask import (
    PRODUCTION_UNET_CONSTRUCTOR,
)
from mlx_generate_ctmr.rflow import sample_rflow, set_timesteps_rflow


def mr_timesteps(*, latent_numel: int, num_inference_steps: int = 30) -> NDArray[np.float32]:
    """Rflow timesteps for an MR latent with ``latent_numel`` voxels (D*H*W).

    MONAI stores the transformed schedule in float16 before the model casts it to
    FP32; ``set_timesteps_rflow`` reproduces that rounding.
    """
    timesteps, _ = set_timesteps_rflow(
        num_inference_steps=num_inference_steps,
        input_img_size_numel=latent_numel,
    )
    return timesteps


def mr_spacing_tensor_ncdhw(spacing_mm: Sequence[float], *, mx: MlxRuntime) -> Array:
    """Return ``spacing_mm * 100`` rounded through FP16 as a ``(1, 3)`` float32 array.

    Mirrors the source's control ingest: scale on the host, round to half
    precision, then feed the network in FP32. Finite positive inputs can overflow
    the FP16 conversion for extreme spacings; the result is not revalidated here.

    Raises:
        InvalidInputError: If there are not three finite, positive values.
    """
    if len(spacing_mm) != 3 or any(
        not math.isfinite(float(value)) or float(value) <= 0 for value in spacing_mm
    ):
        raise InvalidInputError("MRI spacing requires three finite positive values")
    rounded = np.asarray([float(value) * 100.0 for value in spacing_mm], dtype=np.float16)
    return mx.array(rounded.astype(np.float32).reshape(1, 3), dtype=mx.float32)


def sample_mr_latent_ncdhw(
    latent: Array,
    weights: Mapping[str, Array],
    *,
    modality_code: int,
    spacing_mm: Sequence[float],
    guidance_scale: float,
    mx: MlxRuntime,
    num_inference_steps: int = 30,
    constructor: RflowConstructor = PRODUCTION_UNET_CONSTRUCTOR,
) -> Array:
    """Sample an MR latent with modality classifier-free guidance.

    ``latent`` is the initial noise ``(1, 4, D, H, W)``. Each step runs a doubled
    batch, conditioned class (``modality_code``, an index of 8 or more) first and
    unconditional class 0 second, with identical spacing and time, then applies
    ``unconditional + guidance_scale * (conditioned - unconditioned)``. Returns the
    final latent, not yet divided by the scale factor.

    Raises:
        InvalidInputError: If the latent shape, modality code, guidance scale or
            spacing is invalid.
    """
    require_ncdhw(latent, name="MRI latent")
    if tuple(latent.shape[:2]) != (1, 4):
        raise InvalidInputError("MRI latent requires batch=1 and four latent channels")
    if modality_code < 8 or modality_code >= int(cast(int, constructor["num_class_embeds"])):
        raise InvalidInputError("MRI modality is outside the pinned class embedding table")
    if not math.isfinite(guidance_scale) or guidance_scale <= 0:
        raise InvalidInputError("MRI classifier-free guidance must be finite and positive")
    spacing = mr_spacing_tensor_ncdhw(spacing_mm, mx=mx)
    labels = mx.array([modality_code], dtype=mx.int32)
    timesteps = mr_timesteps(
        num_inference_steps=num_inference_steps,
        latent_numel=math.prod(int(size) for size in latent.shape[2:]),
    )

    def velocity(state: Array, timestep: float) -> Array:
        return guided_velocity(
            state, timestep, class_labels=labels, spacing=spacing, weights=weights,
            constructor=constructor, mx=mx, guidance_scale=guidance_scale,
        )

    return sample_rflow(latent.astype(mx.float32), velocity, timesteps, mx=mx)
