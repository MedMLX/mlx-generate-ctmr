"""Paired-mask DDPM schedule, steps and loops against pinned MONAI."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from _torch import DDPMSchedule, from_numpy
from monai.networks.schedulers.ddpm import DDPMScheduler
from numerical import as_numpy

from mlx_generate_ctmr import ddpm, mask_ddpm
from mlx_generate_ctmr._arrays import HostArray

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime


def _monai(steps: int = 1000) -> DDPMScheduler:
    """Return the pinned source DDPM scheduler with ``steps`` inference steps."""
    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        schedule="scaled_linear_beta",
        beta_start=0.0015,
        beta_end=0.0195,
        variance_type="fixed_small",
        clip_sample=False,
    )
    scheduler.set_timesteps(steps)
    return scheduler


def _fix_torch_noise(monkeypatch: pytest.MonkeyPatch, noises: Iterator[HostArray]) -> None:
    """Make the source scheduler draw the given noise arrays in order."""

    def fixed_noise(*args: object, **kwargs: object) -> torch.Tensor:
        """Return the next fixed reference noise sample."""
        return from_numpy(next(noises))

    monkeypatch.setattr(torch, "randn", fixed_noise)


def test_schedules_match_pinned_monai() -> None:
    """Compare the mask DDPM coefficient tables and timestep order with MONAI."""
    reference = cast(DDPMSchedule, _monai())
    mask = mask_ddpm.build_mask_ddpm_schedule()
    for name in ("betas", "alphas", "alphas_cumprod"):
        expected = getattr(reference, name).numpy()
        np.testing.assert_allclose(getattr(mask, name), expected, rtol=1e-5, atol=1e-8)
    np.testing.assert_array_equal(mask.timesteps, np.arange(999, -1, -1, dtype=np.int64))


@pytest.mark.parametrize("timestep", [0, 1, 501, 999])
def test_ddpm_steps_match_monai_with_fixed_noise(
    mx: MlxRuntime, timestep: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare one mask DDPM step with MONAI using fixed noise."""
    sample, epsilon, noise = np.random.default_rng(991).normal(size=(3, 1, 4, 2, 2, 2))
    sample, epsilon, noise = (value.astype(np.float32) for value in (sample, epsilon, noise))
    _fix_torch_noise(monkeypatch, iter([noise]))
    expected, _ = _monai().step(from_numpy(epsilon), timestep, from_numpy(sample))
    schedule = mask_ddpm.build_mask_ddpm_schedule()
    masked, _ = ddpm.ddpm_step_arrays(
        mx.array(epsilon),
        timestep,
        mx.array(sample),
        schedule.betas,
        schedule.alphas,
        schedule.alphas_cumprod,
        label="ddpm",
        schedule_label="DDPM",
        mx=mx,
        noise=mx.array(noise),
    )
    np.testing.assert_allclose(as_numpy(masked), expected.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("steps", [1, 7, 30, 999])
def test_sparse_mask_ddpm_loop_matches_monai(
    mx: MlxRuntime, steps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare a reduced-step mask DDPM trajectory with MONAI."""
    rng = np.random.default_rng(42)
    sample = rng.normal(size=(1, 4, 2, 2, 2)).astype(np.float32)
    noise = rng.normal(size=sample.shape).astype(np.float32)
    scheduler = _monai(steps)
    _fix_torch_noise(monkeypatch, iter([noise] * steps))
    reference = from_numpy(sample)
    for index in range(steps):
        timestep = int(scheduler.timesteps[index].item())
        reference, _ = scheduler.step(reference * 0.1, timestep, reference)
    actual = mask_ddpm.sample_ddpm(
        mx.array(sample),
        lambda z, _t: z * 0.1,
        mask_ddpm.build_mask_ddpm_schedule(num_inference_steps=steps),
        mx=mx,
        step_noises=[mx.array(noise)] * steps,
    )
    np.testing.assert_allclose(as_numpy(actual), reference.numpy(), rtol=2e-5, atol=2e-5)
