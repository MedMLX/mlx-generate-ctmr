"""Property tests for rflow schedules, mask admission, NAX packing, MR contrasts, and cache."""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core import maisi
from medmlx_core.errors import InvalidInputError
from medmlx_core.nax_conv import nax_available
from medmlx_core.volumes import write_volume

from mlx_generate_ctmr import fast_fp32, from_mask, medmlx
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


@given(
    num_inference_steps=st.integers(min_value=1, max_value=12),
    input_img_size_numel=st.integers(min_value=8**3, max_value=64**3),
)
@settings(max_examples=25, deadline=None)
def test_rflow_sample_constant_velocity_matches_sum_dt(
    metal: MlxRuntime, num_inference_steps: int, input_img_size_numel: int
) -> None:
    """Euler integration of a constant velocity equals z + v * sum(dt)."""
    timesteps, next_timesteps = set_timesteps_rflow(
        num_inference_steps=num_inference_steps,
        input_img_size_numel=input_img_size_numel,
    )
    z = metal.ones((1, 4, 2, 2, 2), dtype=metal.float32)
    v = metal.full((1, 4, 2, 2, 2), 0.25, dtype=metal.float32)
    total_dt = sum(
        (float(t) - int(float(nt))) / 1000.0
        for t, nt in zip(timesteps.tolist(), next_timesteps.tolist(), strict=True)
    )
    out = sample_rflow(z, lambda _hidden, _t: v, timesteps, mx=metal)
    expected = np.full((1, 4, 2, 2, 2), 1.0 + 0.25 * total_dt, dtype=np.float32)
    np.testing.assert_allclose(np.asarray(out, dtype=np.float32), expected, rtol=1e-5, atol=1e-5)


@given(
    shape=st.sampled_from([(16, 16, 32), (16, 16, 16), (32, 32, 32), (32, 32, 16)]),
)
@settings(max_examples=8, deadline=None)
def test_ddb9f60_rejected_valid_maisi_grid_leaves_no_output_files(
    shape: tuple[int, int, int],
) -> None:
    """Valid MAISI grids outside SUPPORTED_PRODUCTION_SHAPES leave output_dir clean on failure."""
    import medmlx_core.weights as managed_weights

    def _weights_dir(_id: str) -> Path:
        return weights_dir

    def _require_weights(path: str | Path, **_kwargs: object) -> Path:
        return Path(path)

    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        pytest.MonkeyPatch.context() as mp,
    ):
        tmp_path = Path(tmp_dir)
        mp.setattr(maisi, "MAISI_VALID_XY", frozenset({*maisi.MAISI_VALID_XY, 16, 32}))
        mp.setattr(maisi, "MAISI_VALID_Z", frozenset({*maisi.MAISI_VALID_Z, 16, 32}))
        weights_dir = tmp_path / "weights"
        weights_dir.mkdir(exist_ok=True)
        (weights_dir / "model.safetensors").touch()
        mp.setattr(managed_weights, "weights_dir", _weights_dir)
        mp.setattr(medmlx, "require_weights_dir", _require_weights)

        assert shape not in from_mask.SUPPORTED_PRODUCTION_SHAPES
        label = np.full(shape, 200, dtype=np.int16)
        mask_path = tmp_path / "mask.nii.gz"
        write_volume(mask_path, label, np.diag((1.5, 1.5, 1.5, 1.0)), dtype=np.int16)
        output_dir = tmp_path / "out"
        with pytest.raises(InvalidInputError, match="not production-proven"):
            medmlx.run(
                model="mlx-generate-ctmr-ct",
                ct_intensity_qc=False,
                output_dir=output_dir,
                weights_path=weights_dir,
                label_map_path=mask_path,
            )
        assert not output_dir.exists() or not any(p.is_file() for p in output_dir.rglob("*"))


@given(
    in_channels=st.sampled_from([1, 4, 8, 16]),
    out_channels=st.sampled_from([1, 4, 16]),
    spatial=st.sampled_from([(1, 1, 1), (1, 2, 1), (2, 1, 3), (2, 2, 2)]),
)
@settings(max_examples=12, deadline=None)
def test_ff539d2_nax_trilinear_compiles_for_single_element_and_small_inputs(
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
def test_7dd5c6b_general_mr_accepts_only_unspecified_and_t1(modality: int | str) -> None:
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


@given(fail_attempt=st.booleans())
@settings(max_examples=6, deadline=None)
def test_c805c49_release_mlx_cache_clears_after_every_attempt(
    fail_attempt: bool,
    metal: MlxRuntime,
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

    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        pytest.MonkeyPatch.context() as mp,
    ):
        tmp_path = Path(tmp_dir)
        mp.setattr(medmlx, "_run_once", fake_run_once)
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

        # When mlx.core is absent from sys.modules, a failing medmlx.run must not import it.
        saved = sys.modules.pop("mlx.core")
        try:
            with pytest.raises(InvalidInputError):
                cast("Callable[..., object]", medmlx.run)(
                    model="mlx-generate-ctmr-mr",
                    output_dir=tmp_path / f"out_nomlx_{fail_attempt}",
                    weights_path=tmp_path,
                    modality="ct",
                )
            assert "mlx.core" not in sys.modules
        finally:
            sys.modules["mlx.core"] = saved
