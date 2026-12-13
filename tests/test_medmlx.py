"""CT runner: request rejection before weight download and Metal inference end to end."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from _contracts import WeightContract
from _native_fixture import write_native
from fixture_parameters import load_fixture
from medmlx_core import maisi
from medmlx_core.errors import InvalidInputError
from medmlx_core.outputs import validate_outputs
from medmlx_core.volumes import read_volume, write_volume
from real_mask import real_liver_mask
from scipy.ndimage import binary_fill_holes

from mlx_generate_ctmr import from_mask, maisi_mlx_weights, medmlx
from mlx_generate_ctmr._arrays import FloatArray, HostArray
from mlx_generate_ctmr._records import Catalog, TensorSpec

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "darwin-arm64"


@pytest.mark.parametrize("model", [medmlx.CT_MODEL, medmlx.MR_MODEL, medmlx.MR_BRAIN_MODEL])
def test_describe_example_uses_managed_weights(
    model: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each example must pass request validation with only the managed assets."""
    import medmlx_core.weights as managed_weights

    def download(model_id: str) -> Path:
        raise FileNotFoundError(model_id)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(managed_weights, "weights_dir", download)
    example = cast(dict[str, object], model["example_arguments"])
    if model is medmlx.CT_MODEL:
        # Without size controls, paired CT requires a separate mask archive.
        assert example.get("anatomy_size")
    with pytest.raises(FileNotFoundError, match=str(model["id"])):
        cast("Callable[..., object]", medmlx.run)(model=model["id"], **example)


@pytest.mark.parametrize(
    ("runner", "controls", "existing"),
    [
        ("mlx-generate-ctmr-ct", {"label_map_path": "absent.nii.gz"}, None),
        ("mlx-generate-ctmr-ct", {"anatomy": ["liver"], "num_inference_steps": 0}, None),
        ("mlx-generate-ctmr-mr", {"modality": "ct"}, None),
        ("mlx-generate-ctmr-mr-brain", {"overwrite": "false"}, None),
        ("mlx-generate-ctmr-mr", {"guidance_execution": "unknown"}, None),
        ("mlx-generate-ctmr-ct", {"guidance_execution": "sequential"}, None),
        (
            "mlx-generate-ctmr-ct",
            {"anatomy": ["liver"], "ct_qc_statistics_path": "absent.json"},
            None,
        ),
        (
            "mlx-generate-ctmr-ct",
            {"label_map_path": "mask.nii.gz"},
            "stages/ct_qc/attempt-2/synthetic_ct.nii.gz",
        ),
    ],
    ids=[
        "path", "range", "choice", "boolean", "guidance-mode", "ct-guidance",
        "qc-statistics", "output-conflict",
    ],
)
def test_invalid_arguments_fail_before_downloading_weights(
    runner: str,
    controls: dict[str, object],
    existing: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject every invalid argument and output conflict before any weight download."""
    import medmlx_core.weights as managed_weights

    def download(model_id: str) -> Path:
        """Fail the test: weights must not download for an invalid request."""
        raise AssertionError(f"downloaded {model_id} before checking the arguments")

    monkeypatch.setattr(managed_weights, "weights_dir", download)
    (tmp_path / "mask.nii.gz").touch()
    output = tmp_path / "out"
    if existing is not None:
        (output / existing).parent.mkdir(parents=True)
        (output / existing).touch()
    arguments = {
        key: tmp_path / str(value) if key.endswith("_path") else value
        for key, value in controls.items()
    }
    with pytest.raises(InvalidInputError):
        cast("Callable[..., object]", medmlx.run)(model=runner, output_dir=output, **arguments)


def _tiny_catalog(
    module: WeightContract, networks: dict[str, dict[str, HostArray]], flag: str
) -> Catalog:
    """Build a small network tensor catalog for runner fixtures."""
    catalog: Catalog = {"destination_dtype": "float32", "networks": {}}
    for network, tensors in networks.items():
        items = [
            cast(
                TensorSpec,
                {
                    "name": name,
                    "torch_shape": list(array.shape),
                    "layout": module.classify_torch_layout(name, array.shape),
                    flag: network != "vae" or not name.startswith(("encoder.", "quant_conv")),
                },
            )
            for name, array in tensors.items()
        ]
        catalog["networks"][network] = {
            "tensors": items,
            "tensor_count": len(items),
            "parameter_count": int(sum(array.size for array in tensors.values())),
        }
    return catalog


@pytest.fixture
def tiny_ct(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide tiny native CT network weights and admit a 16-cubed production grid."""
    with load_fixture(FIXTURES / "from_mask.npz") as fixture:
        weights = {
            key.removeprefix("weight."): fixture[key]
            for key in fixture.files
            if key.startswith("weight.")
        }
        constructor = json.loads(str(fixture["metadata"]))["constructor"]
    networks = {
        name: {
            key.removeprefix(f"{name}."): value
            for key, value in weights.items()
            if key.startswith(f"{name}.")
        }
        for name in ("vae", "unet", "controlnet")
    }
    catalog = _tiny_catalog(maisi_mlx_weights, networks, "used_at_from_mask_infer")
    directory = tmp_path / "tiny_ct_weights"
    write_native(directory, networks)
    monkeypatch.setattr(medmlx, "load_catalog", lambda: catalog)
    monkeypatch.setattr(medmlx, "PRODUCTION_VAE_CONSTRUCTOR", constructor["vae"])
    monkeypatch.setattr(medmlx, "PRODUCTION_UNET_CONSTRUCTOR", constructor["unet"])
    monkeypatch.setattr(medmlx, "PRODUCTION_CONTROLNET_CONSTRUCTOR", constructor["controlnet"])
    # Admit a tiny grid; every other gate and the graph stay production code.
    monkeypatch.setattr(maisi, "MAISI_VALID_XY", frozenset({*maisi.MAISI_VALID_XY, 16}))
    monkeypatch.setattr(maisi, "MAISI_VALID_Z", frozenset({*maisi.MAISI_VALID_Z, 16}))
    monkeypatch.setattr(
        from_mask,
        "SUPPORTED_PRODUCTION_SHAPES",
        (*from_mask.SUPPORTED_PRODUCTION_SHAPES, (16, 16, 16)),
    )
    return directory


def test_rejected_mask_shape_leaves_no_outputs(tiny_ct: Path, tmp_path: Path) -> None:
    """A valid MAISI grid that generation does not support writes nothing that blocks a rerun."""
    label = np.tile(real_liver_mask(), (1, 1, 8))
    mask = tmp_path / "mask.nii.gz"
    write_volume(mask, label, np.diag((1.5, 1.5, 1.5, 1.0)), dtype=np.int16)
    output = tmp_path / "out"
    with pytest.raises(InvalidInputError, match="not production-proven"):
        medmlx.run(
            model="mlx-generate-ctmr-ct",
            ct_intensity_qc=False,
            output_dir=output,
            weights_path=tiny_ct,
            label_map_path=mask,
        )
    assert not output.exists() or not any(path.is_file() for path in output.rglob("*"))


def test_from_mask_end_to_end_on_metal(tiny_ct: Path, tmp_path: Path, metal: MlxRuntime) -> None:
    """Exercise a small seeded from-mask pipeline on Metal and reproduce it from the seed."""
    label = real_liver_mask()
    # The tiny crop truncates the lesion, so retain it as part of its host liver.
    label[label == 26] = 1
    affine = np.diag((1.5, 1.5, 1.5, 1.0))
    affine[:3, 3] = (-12.0, -12.0, 30.0)
    mask = tmp_path / "mask.nii.gz"
    write_volume(mask, label, affine, dtype=np.int16)
    first, second = (
        medmlx.run(
            model="mlx-generate-ctmr-ct",
            ct_intensity_qc=False,
            output_dir=tmp_path / name,
            weights_path=tiny_ct,
            label_map_path=mask,
            seed=3,
        )
        for name in ("a", "b")
    )
    ct = read_volume(first["outputs"]["image"], role="ct", dtype=None)
    data = cast(FloatArray, ct.data)
    assert data.shape == (16, 16, 16) and data.dtype == np.float32
    np.testing.assert_array_equal(ct.affine, affine)
    assert int(ct.header["xyzt_units"]) == 2
    assert np.isfinite(data).all() and data.min() >= -1000.0 and data.max() <= 1000.0
    written = read_volume(first["outputs"]["target_mask"], role="target_mask", dtype=None)
    expected = label.copy()
    for z in range(expected.shape[2]):
        support = expected[:, :, z] != 0
        expected[:, :, z][binary_fill_holes(support) & ~support] = 200
    np.testing.assert_array_equal(written.data, expected)
    _, artifacts = validate_outputs(cast("dict[str, object]", first))
    assert set(artifacts) == set(first["outputs"])
    assert artifacts["image"].get("units") == "HU"
    assert artifacts["target_mask"]["kind"] == "label_map"
    assert artifacts["target_mask"].get("labels") == medmlx.output_label_table(
        [int(value) for value in np.unique(expected) if value != 0]
    )
    assert artifacts["mask_qc"]["kind"] == "report"
    for item in artifacts.values():
        expected_space = "not_applicable" if item["kind"] == "report" else "image_physical"
        assert item["coordinate_space"] == expected_space
        assert item.get("grid_of") is None
    repeat = read_volume(second["outputs"]["image"], role="repeat", dtype=None).data
    np.testing.assert_array_equal(data, repeat, err_msg="the same seed must reproduce the same CT")


def test_ct_label_pair_uses_absolute_millimeter_tolerance(tmp_path: Path) -> None:
    image, mask = tmp_path / "ct.nii", tmp_path / "labels.nii"
    affine = np.eye(4)
    affine[0, 3] = 500.0
    ct = np.arange(8, dtype=np.int16).reshape((2, 2, 2))
    labels = np.ones(ct.shape, dtype=np.uint8)
    write_volume(image, ct, affine, dtype=np.int16)
    write_volume(mask, labels, affine, dtype=np.uint8)
    assert medmlx.validate_output_pair(image, mask)["labels"] == [1]
    affine[0, 3] += 0.004
    write_volume(mask, labels, affine, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="affine"):
        medmlx.validate_output_pair(image, mask)
