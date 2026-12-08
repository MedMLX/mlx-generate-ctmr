"""Image DDPM schedule and reverse step for ``ddpm-ct``. No MLX import at load.

``ddpm-ct`` is the released NV-Generate-CT alternative to ``rflow-ct``: the same
autoencoder with a DDPM-scheduled, body-region-conditioned diffusion UNet and
ControlNet (``diff_unet_3d_ddpm-ct.pt`` / ``controlnet_3d_ddpm-ct.pt``), sampled
over the full 1,000-step reverse trajectory. This module is independent of
``mask_ddpm.py`` (the mask-generation DDPM destination): the two share the same
scaled-linear-beta hyperparameters by upstream coincidence, not by code reuse,
and are pinned and tested separately like the rest of this package's per-destination
modules (``rflow.py`` vs. mask generation, ``source_fp32.py`` vs. ``source_vae.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from medmlx_core.layout import require_ncdhw

from mlx_generate_ctmr._arrays import FloatArray

NUM_TRAIN_TIMESTEPS = 1000
NUM_INFERENCE_STEPS = 1000
BETA_START = 0.0015
BETA_END = 0.0195
PREDICTION_TYPE = "epsilon"
VARIANCE_TYPE = "fixed_small"


@dataclass(frozen=True, slots=True)
class DdpmSchedule:
    """Pinned fp32 ``ddpm-ct`` schedule: scaled-linear beta, full reverse trajectory."""

    betas: FloatArray
    alphas: FloatArray
    alphas_cumprod: FloatArray


def build_scaled_linear_schedule_arrays(
    *,
    num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
    beta_start: float = BETA_START,
    beta_end: float = BETA_END,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Build Torch-matched fp32 ``(betas, alphas, alphas_cumprod)`` for scaled-linear beta."""
    # Torch linspace rounds its endpoints/step to fp32, then uses one FMA from
    # the nearer endpoint. A float64 intermediate retains that single rounding.
    start = np.float32(beta_start**0.5)
    end = np.float32(beta_end**0.5)
    step = np.float32((float(end) - float(start)) / (num_train_timesteps - 1))
    indices = np.arange(num_train_timesteps, dtype=np.float64)
    roots = np.where(
        indices < num_train_timesteps // 2,
        float(start) + indices * float(step),
        float(end) - (num_train_timesteps - 1 - indices) * float(step),
    ).astype(np.float32)
    betas = roots * roots
    alphas = np.float32(1.0) - betas
    # The source CPU scheduler accumulates cumprod in double and stores fp32.
    alphas_cumprod = np.cumprod(alphas, dtype=np.float64).astype(np.float32)
    return betas, alphas, alphas_cumprod


def build_ddpm_schedule(
    *,
    num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
    beta_start: float = BETA_START,
    beta_end: float = BETA_END,
) -> DdpmSchedule:
    """Rebuild the pinned ``ddpm-ct`` scaled-linear-beta DDPM schedule in fp32."""

    if int(num_train_timesteps) != NUM_TRAIN_TIMESTEPS:
        raise ValueError(f"ddpm-ct requires num_train_timesteps={NUM_TRAIN_TIMESTEPS}")
    if float(beta_start) != BETA_START:
        raise ValueError(f"ddpm-ct requires beta_start={BETA_START}")
    if float(beta_end) != BETA_END:
        raise ValueError(f"ddpm-ct requires beta_end={BETA_END}")

    betas, alphas, alphas_cumprod = build_scaled_linear_schedule_arrays(
        num_train_timesteps=num_train_timesteps,
        beta_start=beta_start,
        beta_end=beta_end,
    )
    return DdpmSchedule(betas=betas, alphas=alphas, alphas_cumprod=alphas_cumprod)


@lru_cache(maxsize=2)
def _compiled_ddpm_pred(
    mx: MlxRuntime,
) -> Callable[[Array, Array, Array, Array, Array, Array], tuple[Array, Array]]:
    """Compile the pure-array DDPM mean/x0 prediction step."""

    def _pred(
        sample: Array,
        model_output: Array,
        sqrt_beta: Array,
        sqrt_alpha: Array,
        pred_original_coeff: Array,
        current_sample_coeff: Array,
    ) -> tuple[Array, Array]:
        pred_original = (sample - sqrt_beta * model_output) / sqrt_alpha
        pred_prev = pred_original_coeff * pred_original + current_sample_coeff * sample
        return pred_prev, pred_original

    return mx.compile(_pred)


@lru_cache(maxsize=2)
def _compiled_ddpm_noise(mx: MlxRuntime) -> Callable[[Array, Array, Array], Array]:
    """Compile the pure-array DDPM variance-scaled noise addition."""

    def _add(pred_prev: Array, sqrt_variance: Array, step_noise: Array) -> Array:
        return pred_prev + sqrt_variance * step_noise

    return mx.compile(_add)


def ddpm_step_arrays(
    model_output: Array,
    timestep: int,
    sample: Array,
    betas: FloatArray,
    alphas: FloatArray,
    alphas_cumprod: FloatArray,
    *,
    label: str,
    schedule_label: str,
    mx: MlxRuntime,
    noise: Array | None = None,
) -> tuple[Array, Array]:
    """Shared epsilon-prediction, fixed-small-variance, no-clip DDPM reverse step."""
    require_ncdhw(sample, name=f"{label} sample")
    require_ncdhw(model_output, name=f"{label} model_output")
    if tuple(int(dim) for dim in model_output.shape) != tuple(int(dim) for dim in sample.shape):
        raise ValueError(
            f"{label} model_output shape "
            f"{tuple(int(dim) for dim in model_output.shape)} != sample shape "
            f"{tuple(int(dim) for dim in sample.shape)}"
        )
    if int(timestep) < 0 or int(timestep) >= int(alphas_cumprod.shape[0]):
        raise ValueError(f"timestep {timestep} is outside the {schedule_label} schedule")

    alpha_prod_t = alphas_cumprod[int(timestep)]
    alpha_prod_t_prev = alphas_cumprod[int(timestep) - 1] if int(timestep) > 0 else np.float32(1.0)
    beta_prod_t = np.float32(1.0) - alpha_prod_t
    beta_prod_t_prev = np.float32(1.0) - alpha_prod_t_prev

    # These are fp32 CPU scalars in the source scheduler. Keep each rounding
    # before applying the resulting coefficients to the Metal arrays.
    pred_original_coeff = np.sqrt(alpha_prod_t_prev) * betas[int(timestep)] / beta_prod_t
    current_sample_coeff = np.sqrt(alphas[int(timestep)]) * beta_prod_t_prev / beta_prod_t
    pred_prev, pred_original = _compiled_ddpm_pred(mx)(
        sample,
        model_output,
        mx.array(np.sqrt(beta_prod_t), dtype=mx.float32),
        mx.array(np.sqrt(alpha_prod_t), dtype=mx.float32),
        mx.array(pred_original_coeff, dtype=mx.float32),
        mx.array(current_sample_coeff, dtype=mx.float32),
    )
    if int(timestep) == 0:
        return pred_prev, pred_original

    variance = beta_prod_t_prev / beta_prod_t * betas[int(timestep)]
    variance = np.maximum(variance, np.float32(1.0e-20))
    step_noise = (
        noise.astype(mx.float32)
        if noise is not None
        else mx.random.normal(sample.shape).astype(mx.float32)
    )
    require_ncdhw(step_noise, name=f"{label} step noise")
    if tuple(int(dim) for dim in step_noise.shape) != tuple(int(dim) for dim in sample.shape):
        raise ValueError(f"{label} step noise shape must match the sample shape")
    return (
        _compiled_ddpm_noise(mx)(
            pred_prev, mx.array(np.sqrt(variance), dtype=mx.float32), step_noise
        ),
        pred_original,
    )


def ddpm_step(
    model_output: Array,
    timestep: int,
    sample: Array,
    schedule: DdpmSchedule,
    *,
    mx: MlxRuntime,
    noise: Array | None = None,
) -> tuple[Array, Array]:
    """One epsilon-prediction, fixed-small-variance, no-clip DDPM reverse step.

    ``model_output`` is the predicted noise and ``sample`` the current latent, both
    ``(N, C, D, H, W)``. ``timestep`` is an integer in ``0..len(schedule.betas)-1``.
    Returns ``(prev, pred_original)``: the sample for the previous timestep and
    the implied clean sample. Noise is added only for ``timestep > 0``; pass
    ``noise`` (same shape as ``sample``) to make the step deterministic, otherwise
    it is drawn from MLX's global RNG.
    """

    _validate_schedule(schedule)
    return ddpm_step_arrays(
        model_output,
        timestep,
        sample,
        schedule.betas,
        schedule.alphas,
        schedule.alphas_cumprod,
        label="ddpm-ct",
        schedule_label="ddpm-ct",
        mx=mx,
        noise=noise,
    )


def init_latent_ncdhw(
    shape: tuple[int, int, int, int, int],
    *,
    seed: int,
    mx: MlxRuntime,
) -> Array:
    """Seeded fp32 ``mx.random.normal`` NCDHW image latent."""

    if len(shape) != 5:
        raise ValueError(f"ddpm-ct latent shape must be NCDHW; got {tuple(shape)}")
    mx.random.seed(int(seed))
    latent = mx.random.normal(tuple(int(dim) for dim in shape)).astype(mx.float32)
    require_ncdhw(latent, name="ddpm-ct latent noise")
    return latent


def run_ddpm_loop(
    latent: Array,
    predict_eps: Callable[[Array, int], Array],
    timesteps: Sequence[int],
    betas: FloatArray,
    alphas: FloatArray,
    alphas_cumprod: FloatArray,
    *,
    label: str,
    schedule_label: str,
    mx: MlxRuntime,
    step_noises: Sequence[Array] | None = None,
) -> Array:
    """Shared reverse DDPM trajectory loop, evaluating after each step."""
    hidden = latent.astype(mx.float32)
    for index, timestep in enumerate(timesteps):
        eps = predict_eps(hidden, int(timestep))
        noise = None if step_noises is None else step_noises[index]
        hidden, _pred_original = ddpm_step_arrays(
            eps,
            int(timestep),
            hidden,
            betas,
            alphas,
            alphas_cumprod,
            label=label,
            schedule_label=schedule_label,
            mx=mx,
            noise=noise,
        )
        mx.eval(hidden)
    mx.eval(hidden)
    return hidden


def sample_ddpm(
    latent: Array,
    predict_eps: Callable[[Array, int], Array],
    schedule: DdpmSchedule | None = None,
    *,
    mx: MlxRuntime,
    step_noises: list[Array] | None = None,
) -> Array:
    """Run the full 999..0 ``ddpm-ct`` reverse loop, evaluating after every step.

    ``predict_eps(z, t)`` returns the model's noise estimate for latent ``z`` at
    integer timestep ``t``. ``step_noises``, if given, holds one pre-drawn noise
    array per step (1000 entries, in loop order) for reproducible runs. The final
    entry is unused because timestep 0 adds no noise.
    """

    require_ncdhw(latent, name="ddpm-ct latent")
    if schedule is None:
        schedule = build_ddpm_schedule()
    _validate_schedule(schedule)
    if step_noises is not None and len(step_noises) != NUM_INFERENCE_STEPS:
        raise ValueError(
            f"step_noises length {len(step_noises)} != num_inference_steps {NUM_INFERENCE_STEPS}"
        )
    return run_ddpm_loop(
        latent,
        predict_eps,
        range(NUM_TRAIN_TIMESTEPS - 1, -1, -1),
        schedule.betas,
        schedule.alphas,
        schedule.alphas_cumprod,
        label="ddpm-ct",
        schedule_label="ddpm-ct",
        mx=mx,
        step_noises=step_noises,
    )


def validate_scaled_linear_arrays(
    betas: FloatArray,
    alphas: FloatArray,
    alphas_cumprod: FloatArray,
    *,
    label: str,
) -> None:
    """Require pinned (1000,) scaled-linear beta/alpha/alphas_cumprod arrays bit-for-bit."""
    expected_shape = (NUM_TRAIN_TIMESTEPS,)
    for name, values in (
        ("betas", betas),
        ("alphas", alphas),
        ("alphas_cumprod", alphas_cumprod),
    ):
        if values.shape != expected_shape:
            raise ValueError(f"{label} {name} must have shape {expected_shape}")
    expected = build_scaled_linear_schedule_arrays()
    for name, values, reference in (
        ("betas", betas, expected[0]),
        ("alphas", alphas, expected[1]),
        ("alphas_cumprod", alphas_cumprod, expected[2]),
    ):
        if not np.array_equal(values, reference):
            raise ValueError(f"{label} {name} do not match the pinned schedule")


def _validate_schedule(schedule: DdpmSchedule) -> None:
    """Require the schedule arrays to be the pinned (1000,) float schedule bit-for-bit."""
    validate_scaled_linear_arrays(
        schedule.betas,
        schedule.alphas,
        schedule.alphas_cumprod,
        label="ddpm-ct",
    )


__all__ = [
    "BETA_END",
    "BETA_START",
    "NUM_INFERENCE_STEPS",
    "NUM_TRAIN_TIMESTEPS",
    "PREDICTION_TYPE",
    "VARIANCE_TYPE",
    "DdpmSchedule",
    "build_ddpm_schedule",
    "ddpm_step",
    "init_latent_ncdhw",
    "sample_ddpm",
]
