"""Inputs above the old fixed size caps are accepted and earlier sizes are unchanged."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError

from mlx_generate_ctmr import attention
from mlx_generate_ctmr._arrays import as_numpy
from mlx_generate_ctmr.attention import spatial_attention_ncdhw
from mlx_generate_ctmr.attention_budget import device_query_chunk_size
from mlx_generate_ctmr.medmlx import run, validate_arguments

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array

_sdpa = attention._scaled_dot_product_attention  # pyright: ignore[reportPrivateUsage]
_chunked = attention._query_chunked_scaled_dot_product_attention  # pyright: ignore[reportPrivateUsage]


def test_mr_geometry_accepts_sizes_above_the_old_cap() -> None:
    """Only the multiple-of-32 network stride is enforced, not 256**3 voxels or 512 axes."""
    from mlx_generate_ctmr.configurations import ModelConfiguration
    from mlx_generate_ctmr.image_runner import _geometry  # pyright: ignore[reportPrivateUsage]

    class _Config:
        output_size = (32, 32, 32)
        spacing_mm = (1.0, 1.0, 1.0)

    size, _ = _geometry(cast(ModelConfiguration, _Config()), (768, 512, 640), None)
    assert size == (768, 512, 640)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"output_size": (100, 64, 64)}, "multiples of 32"),
        ({"output_size": 64}, "three values"),
        ({"output_size": b"@@@"}, "three values"),
        ({"sliding_window_size": b"@@@"}, "three integers"),
        ({"autoencoder_tp_num_splits": True}, "must be an integer"),
        ({"spacing_mm": (700.0, 1.0, 1.0)}, "FP16-scalable"),
        ({"autoencoder_tp_num_splits": 16, "output_size": (64, 64, 64)}, "cannot safely use"),
    ],
)
def test_mr_preflight_and_run_refuse_the_same_options(
    options: dict[str, object], message: str, tmp_path: Path
) -> None:
    """The argument check refuses what the run refuses, before weights are downloaded."""
    arguments = {"model": "mlx-generate-ctmr-mr", "modality": "mri", **options}
    with pytest.raises(InvalidInputError, match=message):
        cast("Callable[..., None]", validate_arguments)(**arguments)
    with pytest.raises(InvalidInputError, match=message):
        cast("Callable[..., object]", run)(output_dir=tmp_path / "out", **arguments)


def _weights(channels: int, mx: MlxRuntime) -> dict[str, Array]:
    rng = np.random.default_rng(0)
    out: dict[str, Array] = {
        "norm.weight": mx.ones((channels,)),
        "norm.bias": mx.zeros((channels,)),
    }
    for name in ("q", "k", "v"):
        out[f"attn.to_{name}.weight"] = mx.array(
            rng.standard_normal((channels, channels)).astype(np.float32) * 0.3
        )
        out[f"attn.to_{name}.bias"] = mx.zeros((channels,))
    return out


@pytest.mark.parametrize("depth", [33, 40])
def test_attention_accepts_more_than_32768_tokens(mx: MlxRuntime, depth: int) -> None:
    """33 and 40 planes of 32x32 exceed the old 32768-token cap and match unchunked SDPA."""
    channels = 8
    x = mx.array(
        np.random.default_rng(1).standard_normal((1, channels, depth, 32, 32)).astype(np.float32)
    )
    weights = _weights(channels, mx)
    y = spatial_attention_ncdhw(
        x,
        weights,
        num_groups=2,
        eps=1e-6,
        num_head_channels=channels,
        include_fc=False,
        mx=mx,
    )
    assert y.shape == x.shape
    q = mx.random.normal((1, 1, depth * 1024, 8))
    whole = mx.fast.scaled_dot_product_attention(q, q, q, scale=0.35)
    chunked = _sdpa(q, q, q, scale=0.35, allow_query_chunking=True, mx=mx)
    np.testing.assert_allclose(as_numpy(chunked), as_numpy(whole), rtol=1e-4, atol=1e-5)
    assert bool(mx.all(mx.isfinite(y)))


def test_previously_supported_size_keeps_chunk_size(mx: MlxRuntime) -> None:
    """At the old maximum (32768 tokens) the chunk stays 1024 and output is bit-identical."""
    chunk = device_query_chunk_size(
        1,
        8,
        32768,
        32768,
        4,
        device_bytes=int(mx.device_info()["max_recommended_working_set_size"]),
        limit=1024,
    )
    assert chunk == 1024
    q = mx.random.normal((1, 1, 32768, 8))
    legacy = _chunked(q, q, q, scale=0.35, mx=mx, chunk_size=1024)
    current = _sdpa(q, q, q, scale=0.35, allow_query_chunking=True, mx=mx)
    assert np.array_equal(as_numpy(legacy), as_numpy(current))


def test_chunk_shrinks_with_device_memory_and_refuses_unfittable_rows() -> None:
    """Scratch is bounded for any token count; a row that cannot fit raises, not runs."""
    assert device_query_chunk_size(1, 8, 10**6, 10**6, 4, device_bytes=1 << 40, limit=1024) == 1024
    small = device_query_chunk_size(1, 8, 10**6, 10**6, 4, device_bytes=1 << 34, limit=1024)
    assert 1 <= small < 1024
    assert 3 * 8 * 10**6 * 4 * small <= (1 << 34) // 4
    with pytest.raises(ValueError, match="at least"):
        device_query_chunk_size(1, 8, 10**6, 10**6, 4, device_bytes=1 << 20, limit=1024)
