# Model and Runtime Invariants

This document summarizes the schedule, tiling, and runtime invariants enforced by `mlx-generate-ctmr` and checked by the SMT2 proofs under `tests/proofs/` and the property suite in `tests/test_properties.py`.

## Rectified-Flow Timestep Schedule (`src/mlx_generate_ctmr/rflow.py`)

* **Monotonicity and bounds**: `set_timesteps_rflow` rounds transformed timesteps through FP16 and validates that the resulting schedule is finite, non-negative, and monotonically non-increasing (`t[i] >= t[i+1] >= 0`). `sample_rflow` and `step_rflow` reject non-finite, negative, or non-monotone schedules before integrating.
* **Truncation and step size `dt`**: Following MONAI's `RFlowScheduler.step`, `step_rflow` truncates `next_timestep` with `int(float(next_timestep))` and computes `dt = (t - int(next_t)) / T` (`T = num_train_timesteps >= 1`). Because `0 <= int(nt) <= nt <= t` holds on every valid non-increasing non-negative schedule, every step satisfies `dt >= 0`, and the telescoping trajectory sum satisfies:
  `t_0 / T <= sum(dt) < t_0 / T + (N - 1) / T`.
  `tests/proofs/rflow_schedule.smt2` verifies both inequalities in `QF_LRA`.
* **Per-step graph materialization**: `sample_rflow` evaluates `mx.eval(hidden)` at the end of every Euler step so the 30-step UNet/ControlNet graphs are freed incrementally instead of retaining all 30 un-evaluated graphs until loop completion.

## Sliding-Window 4x VAE Decoding (`src/mlx_generate_ctmr/decode.py`)

* **Padding and 4x crop exactness**: `_pad_latent_to_roi` pads each axis `S` to `P = max(S, R)` (`extra = max(R - S, 0)`, `before = extra // 2`, `after = extra - before`). After decoding with spatial expansion `z_scale = 4`, `_crop_decoded_pads` extracts `[4 * before, 4 * P - 4 * after)`, yielding exact extent `4 * S` inside `[0, 4 * P]`.
* **Full window coverage**: Using `medmlx_core.sliding_window.dense_patch_slices` with `1 <= step <= R` (`step = R` when `P == R`, else `max(int(R * (1 - overlap)), 1)` for `overlap in [0, 1)`), every window lies in `[0, P)`, adjacent windows satisfy `start_{i+1} <= start_i + R` (no uncovered gap), and the final window terminates at `P`. `tests/proofs/decode_coverage.smt2` verifies padding, 4x crop exactness, window bounds, continuity, and point coverage in `QF_LIA`.
* **Block-aligned Gaussian blending**: Each latent voxel's Gaussian importance weight (from `medmlx_core.sliding_window.compute_importance_map`, floored at `1e-3`) broadcasts uniformly across its decoded `4x4x4` voxel block, matching MONAI's decoded-space weights on the latent grid.

## Runner and Kernel Invariants

* **Prepared-mask admission before write**: `_run_from_mask` validates the canonical mask shape against `SUPPORTED_PRODUCTION_SHAPES` before creating or writing `_PREPARED_MASK`, leaving rejected runs with an empty output directory.
* **Buffer cache release**: `medmlx.run` releases MLX's buffer cache via `_release_mlx_cache()` in a `finally` block after every attempt (including failures and CT QC retries), without importing `mlx.core` when MLX was not loaded.
* **General MR contrast scope**: General `mr` accepts only unspecified (`8`) and `mri_t1` (`9`); `mri_t2`, `mri_flair`, `mri_mra`, and `mri_swi` are rejected with a message directing callers to `mr-brain`.
* **NAX split-FP16 convolution**: `medmlx_core.nax_conv` deduces pointer address space in `trilinear_2x`, supporting single-element spatial tensors bound in Metal `constant` address space alongside device buffers.
