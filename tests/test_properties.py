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
from medmlx_core.nax_conv import nax_available

from mlx_generate_ctmr import fast_fp32, medmlx
from mlx_generate_ctmr.configurations import get_configuration
from mlx_generate_ctmr.rflow import sample_rflow, set_timesteps_rflow, step_rflow
from mlx_generate_ctmr.source_vae import upsample_trilinear_ncdhw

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


@given(
    t=st.floats(min_value=0.0, max_value=999.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_rflow_step_rejects_non_monotone_or_negative_timesteps(
    metal: MlxRuntime, t: float, delta: float
) -> None:
    """step_rflow and sample_rflow reject increasing schedules and negative timesteps."""
    z = metal.zeros((1, 4, 2, 2, 2), dtype=metal.float32)
    v = metal.ones((1, 4, 2, 2, 2), dtype=metal.float32)
    with pytest.raises(ValueError, match="must not exceed"):
        step_rflow(z, v, t, t + delta)
    with pytest.raises(ValueError, match="non-negative"):
        step_rflow(z, v, -delta, 0.0)
    bad_schedule = np.asarray([t, t + delta], dtype=np.float32)
    with pytest.raises(ValueError, match="monotonically non-increasing"):
        sample_rflow(z, lambda hidden, _step: hidden, bad_schedule, mx=metal)


@pytest.mark.parametrize(
    ("in_channels", "out_channels", "spatial"),
    [
        (1, 1, (1, 1, 1)),
        (4, 4, (1, 1, 1)),
        (8, 16, (1, 2, 1)),
        (16, 4, (2, 1, 3)),
        (4, 16, (2, 2, 2)),
    ],
)
def test_nax_trilinear_compiles_for_single_element_and_small_inputs(
    metal: MlxRuntime,
    in_channels: int,
    out_channels: int,
    spatial: tuple[int, int, int],
) -> None:
    """NAX pack/trilinear kernels handle constant-space 1x1x1 and small shapes bit-identically."""
    if not nax_available(metal, disable_env="MLX_GENERATE_NAX_CONV"):
        pytest.skip("NAX convolution needs an M5-class GPU")
    rng = np.random.default_rng(17)
    x = metal.array((0.25 * rng.standard_normal((1, in_channels, *spatial))).astype(np.float32))
    w = metal.array(
        (0.1 * rng.standard_normal((out_channels, in_channels, 3, 3, 3))).astype(np.float32)
    )
    b = metal.array((0.1 * rng.standard_normal(out_channels)).astype(np.float32))
    fused = fast_fp32.trilinear_conv3d_ncdhw(x, w, b, mx=metal)
    materialized = fast_fp32.conv3d_ncdhw(
        upsample_trilinear_ncdhw(x, mx=metal), w, b, padding=1, mx=metal
    )
    fused_np = np.asarray(fused, dtype=np.float32)
    expected_np = np.asarray(materialized, dtype=np.float32)
    assert np.isfinite(fused_np).all()
    if in_channels == 1:
        # C_in=1 conv3d_ncdhw uses exact-FP32 small_channel_conv3d vs NAX split-FP16.
        np.testing.assert_allclose(fused_np, expected_np, rtol=1e-5, atol=1e-5)
    else:
        np.testing.assert_array_equal(fused_np, expected_np)


@given(
    modality=st.one_of(
        st.integers(min_value=-20, max_value=140),
        st.sampled_from(
            ["mri_t1", "mri_t2", "mri_flair", "mri_mra", "mri_swi", "ct", "unspecified", "bad"]
        ),
    )
)
@settings(max_examples=60, deadline=None)
def test_general_mr_accepts_only_unspecified_and_t1(modality: int | str) -> None:
    """General MR admits only modality 8/9 ('mri_t1') and routes T2/FLAIR/MRA/SWI to mr-brain."""
    mr_cfg = get_configuration("mr")
    brain_cfg = get_configuration("mr-brain")
    allowed_mr = {8, 9, "mri_t1"}
    if modality in allowed_mr:
        assert mr_cfg.modality_index(modality) in (8, 9)
    else:
        with pytest.raises(InvalidInputError, match="use configuration 'mr-brain'"):
            mr_cfg.modality_index(modality)
    if modality in {"mri_t1", "mri_t2", "mri_flair", "mri_mra", "mri_swi"} or (
        isinstance(modality, int) and modality in brain_cfg.modalities
    ):
        assert brain_cfg.modality_index(modality) in brain_cfg.modalities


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
