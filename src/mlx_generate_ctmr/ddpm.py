"""Shared DDPM schedule and step primitives for ``mask_ddpm``. No MLX import at load."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
from medmlx_core.layout import require_ncdhw

from mlx_generate_ctmr._arrays import FloatArray

NUM_TRAIN_TIMESTEPS = 1000
BETA_START = 0.0015
BETA_END = 0.0195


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


__all__ = [
    "BETA_END",
    "BETA_START",
    "NUM_TRAIN_TIMESTEPS",
    "build_scaled_linear_schedule_arrays",
    "ddpm_step_arrays",
    "run_ddpm_loop",
    "validate_scaled_linear_arrays",
]
