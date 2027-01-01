"""Property and regression tests for rflow schedules, NAX packing, MR contrasts, and cache."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError

from mlx_generate_ctmr import medmlx
from mlx_generate_ctmr.rflow import sample_rflow, set_timesteps_rflow, step_rflow

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime


@given(
    num_train_timesteps=st.integers(min_value=1, max_value=2000),
    data=st.data(),
    input_img_size_numel=st.integers(min_value=1, max_value=512**3),
    base_img_size_numel=st.integers(min_value=1, max_value=64**3),
)
@settings(max_examples=80, deadline=None)
def test_rflow_schedule_monotone_and_dt_bounded(
    num_train_timesteps: int,
    data: st.DataObject,
    input_img_size_numel: int,
    base_img_size_numel: int,
) -> None:
    """Generated rflow schedules are finite, monotone non-increasing, and have dt >= 0."""
    num_inference_steps = data.draw(
        st.integers(min_value=1, max_value=min(1000, num_train_timesteps))
    )
    timesteps, next_timesteps = set_timesteps_rflow(
        num_inference_steps=num_inference_steps,
        num_train_timesteps=num_train_timesteps,
        input_img_size_numel=input_img_size_numel,
        base_img_size_numel=base_img_size_numel,
    )
    assert timesteps.shape == (num_inference_steps,)
    assert next_timesteps.shape == (num_inference_steps,)
    assert np.isfinite(timesteps).all()
    assert np.all(timesteps >= 0.0)
    assert np.all(timesteps[:-1] >= timesteps[1:])
    assert float(next_timesteps[-1]) == 0.0
    np.testing.assert_array_equal(next_timesteps[:-1], timesteps[1:])

    dts = [
        (float(t) - int(float(nt))) / float(num_train_timesteps)
        for t, nt in zip(timesteps.tolist(), next_timesteps.tolist(), strict=True)
    ]
    assert all(dt >= 0.0 for dt in dts)
    t0_ratio = float(timesteps[0]) / float(num_train_timesteps)
    upper_bound = t0_ratio + float(num_inference_steps - 1) / float(num_train_timesteps)
    assert sum(dts) >= t0_ratio - 1e-6
    assert sum(dts) < upper_bound + 1e-6


def test_rflow_step_rejects_non_monotone_or_negative_timesteps(metal: MlxRuntime) -> None:
    """step_rflow and sample_rflow reject increasing schedules and negative timesteps."""
    z = metal.zeros((1, 4, 2, 2, 2), dtype=metal.float32)
    v = metal.ones((1, 4, 2, 2, 2), dtype=metal.float32)
    with pytest.raises(ValueError, match="must not exceed"):
        step_rflow(z, v, 100.0, 101.0)
    with pytest.raises(ValueError, match="non-negative"):
        step_rflow(z, v, -1.0, 0.0)
    bad_schedule = np.asarray([100.0, 101.0], dtype=np.float32)
    with pytest.raises(ValueError, match="monotonically non-increasing"):
        sample_rflow(z, lambda hidden, _step: hidden, bad_schedule, mx=metal)


@pytest.mark.parametrize("fail_attempt", [False, True])
def test_run_releases_mlx_cache_after_every_attempt(
    fail_attempt: bool,
    metal: MlxRuntime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_release_mlx_cache clears MLX cached buffers on both completed and failed attempts."""
    # Allocate and free a temporary buffer so MLX holds non-zero cache memory beforehand.
    buf_a = metal.random.normal((1024, 1024))
    metal.eval(buf_a)
    buf_b = buf_a + 1.0
    metal.eval(buf_b)
    del buf_a, buf_b
    assert metal.get_cache_memory() > 0

    def fake_run_once(**_kwargs: object) -> dict[str, object]:
        if fail_attempt:
            raise InvalidInputError("simulated failure")
        return {
            "outputs": {},
            "artifacts": {},
            "details": {},
        }

    monkeypatch.setattr(medmlx, "_run_once", fake_run_once)
    out = tmp_path / f"out_{fail_attempt}"
    if fail_attempt:
        with pytest.raises(InvalidInputError, match="simulated failure"):
            cast("Callable[..., object]", medmlx.run)(
                model="mlx-generate-ctmr-mr",
                output_dir=out,
                weights_path=tmp_path,
            )
    else:
        cast("Callable[..., object]", medmlx.run)(
            model="mlx-generate-ctmr-mr",
            output_dir=out,
            weights_path=tmp_path,
        )
    assert metal.get_cache_memory() == 0


def test_failed_attempt_does_not_import_mlx_core(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When mlx.core is absent from sys.modules, a failing medmlx.run does not import it."""

    def fake_run_once(**_kwargs: object) -> dict[str, object]:
        raise InvalidInputError("simulated failure")

    monkeypatch.setattr(medmlx, "_run_once", fake_run_once)
    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    with pytest.raises(InvalidInputError, match="simulated failure"):
        cast("Callable[..., object]", medmlx.run)(
            model="mlx-generate-ctmr-mr",
            output_dir=tmp_path / "out",
            weights_path=tmp_path,
        )
    assert "mlx.core" not in sys.modules
