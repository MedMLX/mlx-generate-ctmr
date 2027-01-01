"""Fast FP16 1-MMA NAX precision tier and channel-chunked 125-class mask decode tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from fixture_parameters import load_fixture
from numpy.typing import NDArray

from mlx_generate_ctmr import decode, fast_fp16, fast_fp32, from_mask, mask_ddpm, mask_unet, vae
from mlx_generate_ctmr.mask_decode import sliding_window_decode_mask_labels_ncdhw
from mlx_generate_ctmr.precision import precision_mode, vae_arithmetic

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._arrays import NumericArray
    from mlx_generate_ctmr._types import (
        Array,
        ControlnetConstructor,
        MaskUnetConstructor,
        RflowConstructor,
        VaeConstructor,
    )

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "darwin-arm64"


def _load_npz(name: str) -> tuple[dict[str, NumericArray], dict[str, NumericArray], object]:
    with load_fixture(FIXTURES / f"{name}.npz") as fixture:
        metadata = json.loads(str(fixture["metadata"]))
        inputs: dict[str, NumericArray] = {
            key.removeprefix("input."): cast("NumericArray", fixture[key])
            for key in fixture.files
            if key.startswith("input.")
        }
        weights: dict[str, NumericArray] = {
            key.removeprefix("weight."): cast("NumericArray", fixture[key])
            for key in fixture.files
            if key.startswith("weight.")
        }
    return inputs, weights, metadata["constructor"]


def _assert_fp16_close(actual: Array, reference: Array, *, rel_atol: float = 1.5e-2) -> None:
    """Assert finite FP16-tier agreement against an FP32 reference."""
    got = np.asarray(actual, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    assert got.shape == ref.shape
    assert np.isfinite(got).all()
    scale = max(float(np.abs(ref).max()), 1.0)
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=rel_atol * scale)


@pytest.mark.parametrize(
    ("shape", "out_channels", "stride"),
    [
        ((2, 64, 8, 16, 16), 64, 1),
        ((1, 32, 8, 12, 16), 64, 2),
        ((1, 4, 8, 8, 8), 4, 1),
    ],
)
def test_fast_fp16_nax_conv_matches_fast_fp32(
    metal: MlxRuntime, shape: tuple[int, ...], out_channels: int, stride: int
) -> None:
    """1-MMA FP16 NAX convolution produces float16 values agreeing with split-FP16 fast_fp32."""
    from medmlx_core.nax_conv import nax_available

    if not nax_available(metal, disable_env="MLX_GENERATE_NAX_CONV"):
        pytest.skip("NAX convolution needs an M5-class GPU")
    rng = np.random.default_rng(13)
    x = metal.array(rng.standard_normal(shape).astype(np.float32))
    w = metal.array(
        (rng.standard_normal((out_channels, shape[1], 3, 3, 3)) / np.sqrt(27 * shape[1])).astype(
            np.float32
        )
    )
    b = metal.array(rng.standard_normal(out_channels).astype(np.float32))
    ref = fast_fp32.conv3d_ncdhw(x, w, b, padding=1, stride=stride, mx=metal)
    out = fast_fp16.conv3d_ncdhw(x, w, b, padding=1, stride=stride, mx=metal)
    metal.eval(ref, out)
    assert out.dtype == metal.float16
    _assert_fp16_close(out, ref)


@pytest.mark.parametrize("upsample", [False, True])
def test_fast_fp16_fused_norm_conv_trilinear_and_flash_attention(
    metal: MlxRuntime, upsample: bool
) -> None:
    """Fused GroupNorm-SiLU-NAX conv, trilinear conv, and FP16 flash attention match fast_fp32."""
    from medmlx_core.flash_attention import flash_eligible
    from medmlx_core.nax_conv import nax_available

    if not nax_available(metal, disable_env="MLX_GENERATE_NAX_CONV"):
        pytest.skip("NAX kernels need an M5-class GPU")
    rng = np.random.default_rng(17)
    batch, channels, out_channels, groups = 2, 64, 32, 8
    x_host = (2.0 * rng.standard_normal((batch, channels, 4, 8, 8)) + 0.5).astype(np.float32)
    x = metal.array(x_host)
    w = metal.array(
        (rng.standard_normal((out_channels, channels, 3, 3, 3)) / np.sqrt(27 * channels)).astype(
            np.float32
        )
    )
    batch_bias = metal.array(rng.standard_normal((batch, out_channels)).astype(np.float32))
    norm_w = metal.array((1.0 + 0.1 * rng.standard_normal(channels)).astype(np.float32))
    norm_b = metal.array((0.1 * rng.standard_normal(channels)).astype(np.float32))
    scale = 2 if upsample else 1
    residual = metal.array(
        rng.standard_normal((batch, out_channels, 4 * scale, 8 * scale, 8 * scale)).astype(
            np.float32
        )
    )
    ref = fast_fp32.norm_conv3d_ncdhw(
        x,
        w,
        batch_bias,
        norm=(norm_w, norm_b),
        num_groups=groups,
        eps=1e-6,
        apply_silu=True,
        upsample=upsample,
        residual=residual,
        mx=metal,
    )
    out = fast_fp16.norm_conv3d_ncdhw(
        x,
        w,
        batch_bias,
        norm=(norm_w, norm_b),
        num_groups=groups,
        eps=1e-6,
        apply_silu=True,
        upsample=upsample,
        residual=residual,
        mx=metal,
    )
    metal.eval(ref, out)
    assert out.dtype == metal.float16
    _assert_fp16_close(out, ref)

    if not upsample:
        b32 = metal.array(rng.standard_normal(out_channels).astype(np.float32))
        tri_ref = fast_fp32.trilinear_conv3d_ncdhw(x, w, b32, mx=metal)
        tri_out = fast_fp16.trilinear_conv3d_ncdhw(x, w, b32, mx=metal)
        metal.eval(tri_ref, tri_out)
        assert tri_out.dtype == metal.float16
        _assert_fp16_close(tri_out, tri_ref)

        # Verify _HALF_SOURCE flash attention (L divisible by 32, head dim 32).
        tokens = metal.array(rng.standard_normal((1, 64, 64)).astype(np.float32))
        attn_weights = {
            f"attn.to_{proj}.weight": metal.array(
                (rng.standard_normal((64, 64)) / np.sqrt(64)).astype(np.float32)
            )
            for proj in ("q", "k", "v")
        }
        attn_weights.update(
            {
                f"attn.to_{proj}.bias": metal.array(
                    (0.1 * rng.standard_normal(64)).astype(np.float32)
                )
                for proj in ("q", "k", "v")
            }
        )
        attn_weights["attn.out_proj.weight"] = metal.array(
            (rng.standard_normal((64, 64)) / np.sqrt(64)).astype(np.float32)
        )
        attn_weights["attn.out_proj.bias"] = metal.array(
            (0.1 * rng.standard_normal(64)).astype(np.float32)
        )
        assert flash_eligible(
            tokens.astype(metal.float16),
            tokens.astype(metal.float16),
            2,
            metal,
            disable_env="MLX_GENERATE_NAX_CONV",
        )
        attn_ref = fast_fp32.self_attention_tokens(
            tokens, attn_weights, heads=2, scale=32**-0.5, include_fc=True, mx=metal
        )
        attn_out = fast_fp16.self_attention_tokens(
            tokens, attn_weights, heads=2, scale=32**-0.5, include_fc=True, mx=metal
        )
        metal.eval(attn_ref, attn_out)
        assert attn_out.dtype == metal.float16
        _assert_fp16_close(attn_out, attn_ref)


def test_fast_fp16_slabbed_vae_resblock_matches_unslabbed_and_fast_fp32(
    metal: MlxRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunk-aligned FP16 VAE slabbing preserves FP32 group stats and matches unslabbed bits."""
    from medmlx_core.nax_conv import nax_available

    if not nax_available(metal, disable_env="MLX_GENERATE_NAX_CONV"):
        pytest.skip("NAX convolution needs an M5-class GPU")
    rng = np.random.default_rng(43)

    def values(*shape: int) -> Array:
        return metal.array((0.05 * rng.standard_normal(shape)).astype(np.float32))

    # 128 * 128 == GROUP_NORM_CHUNK; depth 10 splits into 8 + 2 slabs on _SLAB_PARTIAL<half>.
    image = values(1, 64, 10, 128, 128)
    conv1 = (values(64, 64, 3, 3, 3), values(64))
    conv2 = (values(64, 64, 3, 3, 3), values(64))
    norm1, norm2 = (values(64), values(64)), (values(64), values(64))

    ref_fp32 = fast_fp32.vae_resblock_ncdhw(
        [image], conv1, conv2, norm1, norm2, None, num_groups=32, eps=1e-6, mx=metal
    )
    unslabbed = fast_fp16.vae_resblock_ncdhw(
        [image], conv1, conv2, norm1, norm2, None, num_groups=32, eps=1e-6, mx=metal
    )
    monkeypatch.setattr(fast_fp32, "_VAE_SLAB_THRESHOLD", 0)
    slabbed = fast_fp16.vae_resblock_ncdhw(
        [image], conv1, conv2, norm1, norm2, None, num_groups=32, eps=1e-6, mx=metal
    )
    metal.eval(ref_fp32, unslabbed, slabbed)
    assert unslabbed.dtype == metal.float16 and slabbed.dtype == metal.float16
    np.testing.assert_array_equal(
        np.asarray(slabbed, dtype=np.float16).view(np.uint16),
        np.asarray(unslabbed, dtype=np.float16).view(np.uint16),
    )
    _assert_fp16_close(slabbed, ref_fp32)


def test_fast_fp16_networks_preserve_fp32_boundaries(
    metal: MlxRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mask UNet, CT from-mask, and mask VAE match fast-fp32 and keep FP32 boundaries."""
    mask_inputs, mask_weights_np, mask_ctor = _load_npz("mask_unet")
    mask_weights = {k: metal.array(v) for k, v in mask_weights_np.items()}
    mask_x = metal.array(mask_inputs["x"])
    mask_t = metal.array(mask_inputs["timesteps"])
    mask_ctx = mask_unet.anatomy_size_context(metal.array(mask_inputs["context"]), mx=metal)
    ctor = cast("MaskUnetConstructor", mask_ctor)

    with precision_mode("fast-fp32"):
        fast_fp32.prepare_unet_weights(mask_weights, metal)
        t_emb_32, eps_32 = mask_unet.denoise_mask_unet_ncdhw(
            mask_x,
            mask_t,
            mask_ctx,
            mask_weights,
            constructor=ctor,
            mx=metal,
            prepared_blocks=mask_unet.prepare_mask_context(mask_ctx, mask_weights, metal),
        )
        ddpm_32 = mask_ddpm.sample_mask_latent_ncdhw(
            anatomy_size=mask_inputs["context"],
            unet_weights=mask_weights,
            constructor=ctor,
            mx=metal,
            num_inference_steps=2,
            input_noise=mask_x,
            seed=0,
        )
        metal.eval(t_emb_32, eps_32, ddpm_32)

    with precision_mode("fast-fp16"):
        fast_fp16.prepare_unet_weights(mask_weights, metal)
        t_emb_16, eps_16 = mask_unet.denoise_mask_unet_ncdhw(
            mask_x,
            mask_t,
            mask_ctx,
            mask_weights,
            constructor=ctor,
            mx=metal,
            prepared_blocks=mask_unet.prepare_mask_context(mask_ctx, mask_weights, metal),
        )
        ddpm_16 = mask_ddpm.sample_mask_latent_ncdhw(
            anatomy_size=mask_inputs["context"],
            unet_weights=mask_weights,
            constructor=ctor,
            mx=metal,
            num_inference_steps=2,
            input_noise=mask_x,
            seed=0,
        )
        metal.eval(t_emb_16, eps_16, ddpm_16)

    assert t_emb_16.dtype == metal.float32
    assert eps_16.dtype == metal.float32
    assert ddpm_16.dtype == metal.float32
    np.testing.assert_array_equal(
        np.asarray(t_emb_16, dtype=np.float32), np.asarray(t_emb_32, dtype=np.float32)
    )
    _assert_fp16_close(eps_16, eps_32)
    _assert_fp16_close(ddpm_16, ddpm_32)
    fast_fp32.drop_packed_weights(mask_weights.values())

    # CT from-mask (ControlNet + UNet + rflow + VAE) under fast-fp16 vs fast-fp32.
    ct_inputs, ct_weights_np, ct_ctors_raw = _load_npz("from_mask")
    ct_ctors = cast("dict[str, object]", ct_ctors_raw)
    unet_w = {
        k.removeprefix("unet."): metal.array(v)
        for k, v in ct_weights_np.items()
        if k.startswith("unet.")
    }
    ctrl_w = {
        k.removeprefix("controlnet."): metal.array(v)
        for k, v in ct_weights_np.items()
        if k.startswith("controlnet.")
    }
    vae_w = {
        k.removeprefix("vae."): metal.array(v)
        for k, v in ct_weights_np.items()
        if k.startswith("vae.")
    }
    ct_x = metal.array(ct_inputs["x"])
    ct_label = np.zeros((1, 1, *(int(dim) * 4 for dim in ct_x.shape[2:])), dtype=np.int16)
    ct_label[:, :, 2:-2, 2:-2, 2:-2] = 200
    ct_label[:, :, 4:10, 4:10, 4:10] = 1
    with precision_mode("fast-fp32"):
        ct_32 = from_mask.sample_ct_from_mask_ncdhw(
            ct_label,
            (1.0, 1.2, 1.5),
            unet_weights=unet_w,
            controlnet_weights=ctrl_w,
            vae_weights=vae_w,
            unet_constructor=cast("RflowConstructor", ct_ctors["unet"]),
            controlnet_constructor=cast("ControlnetConstructor", ct_ctors["controlnet"]),
            vae_constructor=cast("VaeConstructor", ct_ctors["vae"]),
            mx=metal,
            scale_factor=1.25,
            latent=ct_x,
            num_inference_steps=2,
            roi=(4, 4, 4),
        )
    with precision_mode("fast-fp16"):
        ct_16 = from_mask.sample_ct_from_mask_ncdhw(
            ct_label,
            (1.0, 1.2, 1.5),
            unet_weights=unet_w,
            controlnet_weights=ctrl_w,
            vae_weights=vae_w,
            unet_constructor=cast("RflowConstructor", ct_ctors["unet"]),
            controlnet_constructor=cast("ControlnetConstructor", ct_ctors["controlnet"]),
            vae_constructor=cast("VaeConstructor", ct_ctors["vae"]),
            mx=metal,
            scale_factor=1.25,
            latent=ct_x,
            num_inference_steps=2,
            roi=(4, 4, 4),
        )
    assert ct_16.latent.dtype == metal.float32
    assert ct_16.decoded.dtype == metal.float32
    assert ct_16.hu.dtype == metal.float32
    _assert_fp16_close(ct_16.latent, ct_32.latent)
    _assert_fp16_close(ct_16.decoded, ct_32.decoded)

    # Mask VAE (ConvTranspose3d phase upsample + 125-channel FP32 logits).
    mvae_inputs, mvae_weights_np, mvae_ctor = _load_npz("mask_decode")
    mvae_w = {k: metal.array(v) for k, v in mvae_weights_np.items()}
    mvae_z = metal.array(mvae_inputs["z"])
    with precision_mode("fast-fp32"):
        _, logits_32 = vae.decode_vae_ncdhw(
            mvae_z,
            mvae_w,
            constructor=cast("VaeConstructor", mvae_ctor),
            mx=metal,
            arithmetic=vae_arithmetic(),
        )
        metal.eval(logits_32)
    with precision_mode("fast-fp16"):
        _, logits_16 = vae.decode_vae_ncdhw(
            mvae_z,
            mvae_w,
            constructor=cast("VaeConstructor", mvae_ctor),
            mx=metal,
            arithmetic=vae_arithmetic(),
        )
        metal.eval(logits_16)
    assert logits_16.dtype == metal.float32
    _assert_fp16_close(logits_16, logits_32)

    # Non-NAX fallback under fast-fp16 must also remain finite and close to fast-fp32.
    monkeypatch.setenv("MLX_GENERATE_NAX_CONV", "0")
    with precision_mode("fast-fp16"):
        _, eps_fallback = mask_unet.denoise_mask_unet_ncdhw(
            mask_x, mask_t, mask_ctx, mask_weights, constructor=ctor, mx=metal
        )
        metal.eval(eps_fallback)
    assert eps_fallback.dtype == metal.float32
    _assert_fp16_close(eps_fallback, eps_32)


def test_channel_chunked_mask_decode_matches_monolithic_and_lowers_peak(
    metal: MlxRuntime,
) -> None:
    """Real 125-class tiled mask VAE decode matches monolithic bit-for-bit at lower peak."""
    _inputs, weights_np, ctor_raw = _load_npz("mask_decode")
    weights = {k: metal.array(v) for k, v in weights_np.items()}
    ctor = cast("VaeConstructor", ctor_raw)
    rng = np.random.default_rng(71)
    # 16^3 latent -> 64^3 decoded with 125 classes across 4 overlapping 48x48x64 windows.
    latent = metal.array(rng.standard_normal((1, 4, 16, 16, 16)).astype(np.float32))
    lookup = np.concatenate([np.arange(124, dtype=np.int32), np.array([200], dtype=np.int32)])
    metal.eval(latent, *weights.values())

    def run_and_measure(chunk_size: int | None) -> tuple[NDArray[np.int32], int]:
        metal.clear_cache()
        metal.reset_peak_memory()
        labels = sliding_window_decode_mask_labels_ncdhw(
            latent,
            weights,
            label_id_map=lookup,
            constructor=ctor,
            mx=metal,
            roi=(12, 12, 16),
            overlap=0.5,
            scale_factor=1.25,
            channel_chunk_size=chunk_size,
        )
        peak = metal.get_peak_memory()
        return np.asarray(labels, dtype=np.int32), peak

    mono_labels, mono_peak = run_and_measure(None)
    chunk_labels, chunk_peak = run_and_measure(16)

    np.testing.assert_array_equal(chunk_labels, mono_labels)
    assert set(np.unique(chunk_labels).tolist()) <= set(lookup.tolist())
    assert chunk_peak < mono_peak * 0.75, (
        f"expected channel-chunked peak ({chunk_peak / 1e6:.1f} MB) to drop sharply below "
        f"monolithic ({mono_peak / 1e6:.1f} MB)"
    )

    # Non-finite latent logits must raise via INVALID_LABEL on the chunked Metal path.
    nan_latent = metal.full((1, 4, 6, 6, 6), float("nan"), dtype=metal.float32)
    with pytest.raises(ValueError, match="non-finite"):
        decode.sliding_window_decode_labels_ncdhw(
            nan_latent,
            weights,
            label_id_map=lookup,
            constructor=ctor,
            mx=metal,
            roi=(4, 4, 6),
            overlap=0.5,
            channel_chunk_size=16,
        )
