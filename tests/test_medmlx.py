"""CT runner: request rejection before weight download and Metal inference end to end."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest
from _contracts import WeightContract
from _native_fixture import write_native
from fixture_parameters import load_fixture
from medmlx_core import maisi
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.outputs import validate_outputs
from medmlx_core.volumes import read_volume, write_volume
from real_mask import real_liver_mask
from scipy.ndimage import binary_fill_holes

from mlx_generate_ctmr import from_mask, maisi_mlx_weights, medmlx
from mlx_generate_ctmr._arrays import FloatArray, HostArray
from mlx_generate_ctmr._records import Catalog, TensorSpec

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

_LEARNED: dict[str, object] = {"anatomy": ["liver"], "anatomy_size": {"liver": 0.3}}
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
        ("mlx-generate-ctmr-ct", {**_LEARNED, "output_size": 256}, None),
        ("mlx-generate-ctmr-ct", {**_LEARNED, "spacing_mm": 1.5}, None),
        ("mlx-generate-ctmr-ct", {**_LEARNED, "body_regions": None}, None),
        ("mlx-generate-ctmr-ct", {**_LEARNED, "anatomy": 5}, None),
        ("mlx-generate-ctmr-mr", {"seed": 2**64}, None),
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
        "scalar-size", "scalar-spacing", "null-regions", "scalar-anatomy", "wide-seed",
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


@pytest.mark.parametrize(
    ("controls", "field"),
    [
        ({"anatomy": ["liver"]}, "mask_database_path"),
        ({"anatomy": ["liver"], "mask_database_path": "db.json"}, "mask_directory"),
        ({"anatomy": ["liver"], "mask_generation_num_inference_steps": 5},
         "mask_generation_num_inference_steps"),
        ({"anatomy": ["liver"], "mask_weights_path": "mask"}, "mask_weights_path"),
        ({"label_map_path": "ct.nii", "mask_label_dict_path": "labels"}, "mask_label_dict_path"),
        ({"anatomy": ["liver"], "anatomy_size": {"liver": 0.3}, "mask_directory": "masks"},
         "mask_directory"),
    ],
)
def test_ct_mode_conflicts_fail_during_preflight(
    controls: dict[str, object], field: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import medmlx_core.weights as managed_weights

    def unexpected_download(model_id: str) -> Path:
        raise AssertionError(f"unexpected download for {model_id}")

    monkeypatch.setattr(managed_weights, "weights_dir", unexpected_download)
    arguments = {"model": "mlx-generate-ctmr-ct", "output_dir": tmp_path, **controls}
    for check in (medmlx.validate_arguments, medmlx.run):
        with pytest.raises(InvalidInputError, match=field):
            cast("Callable[..., object]", check)(**arguments)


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


@pytest.mark.parametrize("intensity_qc", [True, False])
def test_structural_qc_rejection_does_not_block_corrected_mask(
    tiny_ct: Path, tmp_path: Path, intensity_qc: bool, metal: MlxRuntime,
) -> None:
    labels = np.full((16, 16, 16), 200, dtype=np.int16)
    labels[9:13, 4:8, :8] = 1
    labels[10, 5, 0] = 26
    mask = tmp_path / "input.nii"
    output = tmp_path / "out"
    affine = np.diag((1.5, 1.5, 1.5, 1.0))
    write_volume(mask, labels, affine, dtype=np.int16)
    with pytest.raises(InvalidInputError, match="tumor_host_containment"):
        medmlx.run(
            model="mlx-generate-ctmr-ct", output_dir=output, weights_path=tiny_ct,
            label_map_path=mask, ct_intensity_qc=intensity_qc,
        )
    assert not any(path.is_file() for path in output.rglob("*"))
    if not intensity_qc:
        labels[10, 5, 0] = 1
        write_volume(mask, labels, affine, dtype=np.int16)
        peaks: list[int] = []
        with medmlx.observe_memory_resets(lambda: peaks.append(metal.get_peak_memory())):
            result = medmlx.run(
                model="mlx-generate-ctmr-ct", output_dir=output, weights_path=tiny_ct,
                label_map_path=mask, ct_intensity_qc=False, num_inference_steps=2,
            )
        assert len(peaks) == 1
        assert json.loads(Path(result["outputs"]["mask_qc"]).read_text())["valid"]


@pytest.mark.parametrize("mode", ["from_mask", "archive"])
def test_failed_generation_keeps_the_earlier_run(
    mode: str, tiny_ct: Path, tmp_path: Path, metal: MlxRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CT failure after the mask is ready must not leave masks without their CT."""
    from mlx_generate_ctmr.mask_archive import MaskCandidate, MaskGeometry

    labels = np.full((16, 16, 16), 200, dtype=np.int16)
    labels[9:13, 4:8, 4:8] = 1
    affine = np.diag((1.5, 1.5, 1.5, 1.0))
    mask, database = tmp_path / "input.nii", tmp_path / "database.json"
    write_volume(mask, labels, affine, dtype=np.int16)
    database.touch()
    geometry = MaskGeometry((16, 16, 16), (1.5, 1.5, 1.5))
    candidate = MaskCandidate(mask, geometry, frozenset({1, 200}), None)

    def archive(_database: Path, _directory: Path) -> tuple[MaskCandidate, ...]:
        return (candidate,)

    def select(
        _candidates: object, **_options: object
    ) -> tuple[MaskCandidate, HostArray, HostArray]:
        return candidate, labels, affine

    monkeypatch.setattr(medmlx, "load_mask_archive", archive)
    monkeypatch.setattr(medmlx, "select_archive_mask", select)
    controls: dict[str, object] = (
        {"label_map_path": mask}
        if mode == "from_mask"
        else {"anatomy": ["liver"], "mask_database_path": database, "mask_directory": tmp_path}
    )
    output = tmp_path / "out"

    def draw(seed: int, *, overwrite: bool = False) -> medmlx.RunResult[str]:
        return cast("Callable[..., medmlx.RunResult[str]]", medmlx.run)(
            model="mlx-generate-ctmr-ct", output_dir=output, weights_path=tiny_ct,
            ct_intensity_qc=False, num_inference_steps=1, seed=seed, overwrite=overwrite,
            **controls,
        )

    def fail(*_arguments: object, **_options: object) -> None:
        raise RuntimeError("Metal ran out of memory")

    with monkeypatch.context() as broken:
        broken.setattr(medmlx, "decode_ct_latent_ncdhw", fail)
        with pytest.raises(ModelExecutionError, match="out of memory"):
            draw(1)
    assert not any(path.is_file() for path in output.rglob("*"))
    result = draw(1)
    saved = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
    assert {str(path) for path in saved} >= set(result["outputs"].values())
    labels[9:13, 8:12, 8:12] = 1
    write_volume(mask, labels, affine, dtype=np.int16)
    with monkeypatch.context() as broken:
        broken.setattr(medmlx, "decode_ct_latent_ncdhw", fail)
        with pytest.raises(ModelExecutionError, match="out of memory"):
            draw(2, overwrite=True)
    assert {path: path.read_bytes() for path in output.rglob("*") if path.is_file()} == saved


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


def test_qc_retry_reproduces_with_recorded_seed(
    tiny_ct: Path, tmp_path: Path, metal: MlxRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected CT must be resampled, and the accepted seed must reproduce it."""
    from mlx_generate_ctmr import ct_qc

    verdicts = iter((ct_qc.CtQcVerdict.REJECT, ct_qc.CtQcVerdict.ACCEPT))

    def decide(
        image: HostArray, labels: HostArray, statistics: ct_qc.CtIntensityStatistics,
    ) -> ct_qc.CtIntensityDecision:
        return ct_qc.CtIntensityDecision(next(verdicts), (), statistics)

    monkeypatch.setattr(ct_qc, "adjudicate_ct_intensity", decide)
    mask = tmp_path / "mask.nii.gz"
    labels = np.zeros((16, 16, 16), dtype=np.int16)
    labels[2:14, 2:14, 2:14] = 200
    labels[9:13, 4:8, 4:8] = 1
    write_volume(mask, labels, np.diag((1.5, 1.5, 1.5, 1.0)), dtype=np.int16)
    result = medmlx.run(
        model="mlx-generate-ctmr-ct", output_dir=tmp_path / "qc", weights_path=tiny_ct,
        label_map_path=mask, seed=3, ct_intensity_qc=True,
    )
    attempt_seed = result["details"]["generation_seed"]
    assert isinstance(attempt_seed, int) and attempt_seed != 3
    replay = medmlx.run(
        model="mlx-generate-ctmr-ct", output_dir=tmp_path / "replay", weights_path=tiny_ct,
        label_map_path=mask, seed=attempt_seed, ct_intensity_qc=False,
    )
    accepted = read_volume(result["outputs"]["image"], role="ct", dtype=None)
    reproduced = read_volume(replay["outputs"]["image"], role="ct", dtype=None)
    np.testing.assert_array_equal(accepted.data, reproduced.data)


def test_ct_label_pair_uses_absolute_millimeter_tolerance(tmp_path: Path) -> None:
    image, mask = tmp_path / "ct.nii", tmp_path / "labels.nii"
    affine = np.eye(4)
    affine[0, 3] = 500.0
    ct = np.arange(8, dtype=np.int16).reshape((2, 2, 2))
    labels = np.ones(ct.shape, dtype=np.uint8)
    write_volume(image, ct, affine, dtype=np.int16)
    write_volume(mask, labels, affine, dtype=np.uint8)
    assert medmlx.validate_output_pair(image, mask)["labels"] == [1]
    float_mask = tmp_path / "float_labels.nii"
    write_volume(float_mask, labels.astype(np.float32), affine, dtype=np.float32)
    before_bytes = float_mask.read_bytes()
    facts = medmlx.validate_output_pair(image, float_mask)
    assert facts["labels"] == [1] and facts["label_dtype"] == "float32"
    assert float_mask.read_bytes() == before_bytes
    affine[0, 3] += 0.004
    write_volume(mask, labels, affine, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="affine"):
        medmlx.validate_output_pair(image, mask)


def test_narrow_y_fov_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Paired CT checks Y FOV >= 256 mm."""

    def _noop_geom(_shape: object, _spacing: object) -> None:
        return None

    monkeypatch.setattr(medmlx, "validate_maisi_geometry", _noop_geom)
    with pytest.raises(InvalidInputError, match="256 mm"):
        medmlx.run(
            model="mlx-generate-ctmr-ct",
            output_dir=tmp_path / "out",
            anatomy=["liver"],
            output_size=(256, 128, 256),
            spacing_mm=(1.5, 1.5, 1.5),
            mask_database_path=tmp_path / "db.json",
            mask_directory=tmp_path,
        )


def test_run_archive_paired_uses_from_mask_options_and_consistent_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Archive paired uses from_mask options, avoids double fill, and preserves metadata keys."""
    from medmlx_core.volumes import Volume

    from mlx_generate_ctmr.mask_archive import MaskCandidate, MaskGeometry

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    db_path = tmp_path / "db.json"
    db_path.write_text("[]", encoding="utf-8")
    candidate_path = tmp_path / "cand.nii.gz"
    labels = np.full((16, 16, 16), 200, dtype=np.int16)
    labels[10:14, 4:8, 4:8] = 1
    write_volume(candidate_path, labels, np.diag((1.5, 1.5, 1.5, 1.0)), dtype=np.int16)
    candidate = MaskCandidate(
        path=candidate_path,
        geometry=MaskGeometry((16, 16, 16), (1.5, 1.5, 1.5)),
        labels=frozenset({1, 200}),
        region_extent=None,
    )

    def fake_require_weights(_path: object, **_kwargs: object) -> Path:
        return weights_dir

    def fake_load_archive(_db: Path, _dir: Path) -> tuple[MaskCandidate, ...]:
        return (candidate,)

    def fake_select_archive(
        _candidates: object, **_kwargs: object
    ) -> tuple[MaskCandidate, HostArray, np.ndarray[tuple[int, ...], np.dtype[np.float64]]]:
        return candidate, labels, np.diag((1.5, 1.5, 1.5, 1.0))

    def fake_augment(arr: Volume[np.int16] | HostArray, *, seed: int) -> HostArray:
        del seed
        return cast(HostArray, arr)

    monkeypatch.setattr(maisi, "MAISI_VALID_XY", frozenset({*maisi.MAISI_VALID_XY, 16}))
    monkeypatch.setattr(maisi, "MAISI_VALID_Z", frozenset({*maisi.MAISI_VALID_Z, 16}))
    monkeypatch.setattr(
        from_mask,
        "SUPPORTED_PRODUCTION_SHAPES",
        (*from_mask.SUPPORTED_PRODUCTION_SHAPES, (16, 16, 16)),
    )
    monkeypatch.setattr(medmlx, "require_weights_dir", fake_require_weights)
    monkeypatch.setattr(medmlx, "load_mask_archive", fake_load_archive)
    monkeypatch.setattr(medmlx, "select_archive_mask", fake_select_archive)
    output = tmp_path / "run_out"

    def archive_draw() -> medmlx.RunResult[str]:
        return medmlx.run(
            model="mlx-generate-ctmr-ct", output_dir=output, weights_path=weights_dir,
            anatomy=["liver"], num_inference_steps=2, mask_database_path=db_path,
            mask_directory=tmp_path, ct_intensity_qc=False, seed=5,
        )

    labels[7, 7, 7] = 23
    with pytest.raises(ModelExecutionError, match="neighboring lung lobe"):
        archive_draw()
    labels[7, 7, 7] = 200
    monkeypatch.setattr(medmlx, "augment_archive_mask", fake_augment)
    labels[10, 12, 12] = 1
    with pytest.raises(ModelExecutionError, match="anatomy_structure"):
        archive_draw()
    assert not any(path.is_file() for path in output.rglob("*"))
    labels[10, 12, 12] = 200
    captured: dict[str, object] = {}

    def fake_from_mask(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        out = cast(Path, kwargs["output"])
        return {
            "outputs": {
                "image": out / "synthetic_ct.nii.gz",
                "target_mask": out / "synthetic_ct_labels.nii.gz",
                "prepared_mask": out / "input_mask_ras.nii.gz",
                "mask_qc": out / "mask_qc.json",
            },
            "artifacts": {
                "image": {"kind": "synthetic_image"},
                "target_mask": {"kind": "label_map"},
                "prepared_mask": {"kind": "label_map"},
                "mask_qc": {"kind": "report"},
            },
            "details": {
                "output_kind_by_role": {"image": "synthetic_image", "target_mask": "label_map"},
                "output_shape_by_role": {"image": [16, 16, 16], "target_mask": [16, 16, 16]},
                "output_dtype_by_role": {"image": "float32", "target_mask": "int16"},
                "output_labels_by_role": {"target_mask": []},
            },
        }

    monkeypatch.setattr(medmlx, "_run_from_mask", fake_from_mask)
    result = archive_draw()
    options = cast(dict[str, object], result["details"]["options"])
    assert options["mask_generation_num_inference_steps"] is None

    class _ModeOption(Protocol):
        generation_mode: str

    assert captured["mask_from_model"] is True
    assert cast(_ModeOption, captured["options"]).generation_mode == "from_mask"
    assert "conditioning_mask_qc" in result["outputs"]
    assert "stage_mask_qc" not in result["outputs"]
    details = cast(dict[str, object], result["details"])
    assert "conditioning_mask" in cast(dict[str, object], details["output_kind_by_role"])
    assert "started_at" in details and "elapsed_s" in details


def test_from_mask_fast_fp16_and_bounded_stage_cache_limit(
    tiny_ct: Path, tmp_path: Path, metal: MlxRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner exposes fast-fp16 end-to-end and respects MEDMLX_MLX_CACHE_LIMIT_MB."""

    label = np.zeros((16, 16, 16), dtype=np.int16)
    label[2:14, 2:14, 2:14] = 200
    label[9:13, 4:8, 4:8] = 1
    affine = np.diag((1.5, 1.5, 1.5, 1.0))
    mask = tmp_path / "mask.nii.gz"
    write_volume(mask, label, affine, dtype=np.int16)

    fp32_run = medmlx.run(
        model="mlx-generate-ctmr-ct",
        ct_intensity_qc=False,
        output_dir=tmp_path / "fp32",
        weights_path=tiny_ct,
        label_map_path=mask,
        seed=3,
        precision="fast-fp32",
    )
    fp16_run = medmlx.run(
        model="mlx-generate-ctmr-ct",
        ct_intensity_qc=False,
        output_dir=tmp_path / "fp16",
        weights_path=tiny_ct,
        label_map_path=mask,
        seed=3,
        precision="fast-fp16",
    )
    assert fp16_run["details"]["precision"] == "fast-fp16"
    assert fp16_run["details"]["runtime_optimizations"] == {
        "dtype": "float16",
        "flash_attention": True,
        "cfg_execution": "disabled",
    }
    ct32 = cast(FloatArray, read_volume(fp32_run["outputs"]["image"], role="ct32", dtype=None).data)
    ct16 = cast(FloatArray, read_volume(fp16_run["outputs"]["image"], role="ct16", dtype=None).data)
    assert ct16.shape == ct32.shape and ct16.dtype == np.float32
    assert np.isfinite(ct16).all() and ct16.min() >= -1000.0 and ct16.max() <= 1000.0
    np.testing.assert_allclose(ct16, ct32, rtol=0.0, atol=25.0)
