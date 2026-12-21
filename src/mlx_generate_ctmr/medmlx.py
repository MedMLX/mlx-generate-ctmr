"""MedMLX model declaration and end-to-end runner for NV-Generate (MAISI CT, MR, MR-Brain).

The runner covers mode dispatch, the from-mask CT stage, the paired mask and
composition stages, NIfTI readers/writers, MAISI mask preparation and QC,
output validation, and the paired child-seed derivation. MR configurations are
dispatched to ``mlx_generate_ctmr.image_runner``.

Run records, generation specs, asset staging, the model registry, and readiness
belong to the calling host application (for example the ``medmlx`` package).
Weights are explicit native safetensors directories. The image arithmetic needs the Apple
Silicon Metal GPU; there is no CPU fallback. Generated volumes are synthetic
research data, not for clinical use.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

from mlx_generate_ctmr._arrays import Float64Array, HostArray, NumericArray

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from mlx_generate_ctmr._types import Array, VaeConstructor
    from mlx_generate_ctmr.image_runner import ImageRequest

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    MissingDependencyError,
    ModelExecutionError,
)
from medmlx_core.files import publish
from medmlx_core.geometry import same_grid
from medmlx_core.maisi import (
    MAISI_LABELS,
    NV_GENERATE_CT_SIZE_CONTROL_PATHOLOGIES,
    NvGenerateAnatomySize,
    maisi_label,
    normalize_maisi_anatomy_name,
    validate_maisi_geometry,
)
from medmlx_core.outputs import Artifact, OutputLabel, artifact
from medmlx_core.runtime import (
    CACHE_LIMIT_VARIABLE,
    import_mlx,
    mlx_default_device_name,
    probe_mlx_runtime,
    recommended_cache_limit_bytes,
)
from medmlx_core.transforms import orient, orientation_transform
from medmlx_core.volumes import read_volume, write_volume

from mlx_generate_ctmr._morphology import fill_label_envelope_holes
from mlx_generate_ctmr._records import (
    Catalog,
    ImageFacts,
    JsonObject,
    MaskFacts,
    PairFacts,
    RunResult,
)
from mlx_generate_ctmr.attention_budget import attention_memory_budget
from mlx_generate_ctmr.configurations import Configuration, get_configuration
from mlx_generate_ctmr.decode import DEFAULT_OVERLAP, DEFAULT_ROI_SIZE
from mlx_generate_ctmr.from_mask import (
    FromMaskLatent,
    decode_ct_latent_ncdhw,
    require_supported_production_shape,
    sample_ct_latent_ncdhw,
)
from mlx_generate_ctmr.maisi_mlx_common import (
    PINNED_MONAI_REVISION,
    PINNED_NV_GENERATE_REVISION,
    source_pins,
)
from mlx_generate_ctmr.maisi_mlx_from_mask import (
    PRODUCTION_CONTROLNET_CONSTRUCTOR,
    PRODUCTION_UNET_CONSTRUCTOR,
    PRODUCTION_VAE_CONSTRUCTOR,
)
from mlx_generate_ctmr.maisi_mlx_mask_weights import load_catalog as load_mask_catalog
from mlx_generate_ctmr.maisi_mlx_weights import load_catalog
from mlx_generate_ctmr.mask_archive import (
    MaskGeometry,
    load_mask_archive,
    resample_mask_geometry,
    select_archive_mask,
)
from mlx_generate_ctmr.mask_augmentation import augment_archive_mask
from mlx_generate_ctmr.mask_condition import (
    MASK_ANATOMY_SIZE_SLOTS,
    prepare_mask_generation_controls,
    select_canonical_mask_labels_ncdhw,
)
from mlx_generate_ctmr.mask_ddpm import PRODUCTION_MASK_LATENT_SHAPE, sample_mask_latent_ncdhw
from mlx_generate_ctmr.mask_decode import (
    load_mask_label_id_map,
    sliding_window_decode_mask_labels_ncdhw,
)
from mlx_generate_ctmr.mask_postprocess import postprocess_mask
from mlx_generate_ctmr.mask_qc import validate_write_and_require_maisi_mask
from mlx_generate_ctmr.mask_unet import PRODUCTION_MASK_UNET_CONSTRUCTOR
from mlx_generate_ctmr.mask_vae import PRODUCTION_MASK_VAE_CONSTRUCTOR
from mlx_generate_ctmr.precision import (
    PRECISIONS,
    Precision,
    active_precision,
    precision_mode,
)
from mlx_generate_ctmr.weights import (
    load_mask_network,
    load_network,
    network_file,
)

MODEL_ID: Final = "mlx-generate-ctmr"
MASK_SPACING_MM: Final = (1.5, 1.5, 1.5)
MASK_ORIENTATION: Final = ("R", "A", "S")
WARNING: Final = (
    "Synthetic model output is not patient data, not ground truth, and must be labeled "
    "before an application turns it into teaching content."
)

# Paired-mask grid (voxels) and the released mask-generation network definitions.
_MASK_SHAPE = (256, 256, 256)
_MASK_LATENT_SHAPE = PRODUCTION_MASK_LATENT_SHAPE
_MASK_UNET_CONSTRUCTOR = PRODUCTION_MASK_UNET_CONSTRUCTOR

_SYNTHETIC_CT = "synthetic_ct.nii.gz"
_SYNTHETIC_LABEL = "synthetic_ct_label.nii.gz"
_PREPARED_MASK = "input_mask_ras.nii.gz"
_MASK_QC = "mask_qc.json"
_MASK_STAGE_DIR = ("stages", "mask")
_GENERATED_MASK = "generated_mask.nii.gz"
_CONDITIONING_MASK = "conditioning_mask.nii.gz"
_CT_NETWORKS = ("vae", "unet", "controlnet")
_MASK_NETWORKS = ("unet", "vae")
_VALID_LABELS = frozenset((*range(133), 200))
_RUNTIME_ERRORS = (OSError, RuntimeError, ValueError)
_CT_WEIGHTS_HINT = "Download the CT safetensors weights from MedMLX/mlx-generate-ctmr."
_MASK_WEIGHTS_HINT = "Download the paired-mask safetensors weights from MedMLX/mlx-generate-ctmr."
_MASK_WEIGHTS_LABEL = "NV-Generate-CT mask-generation weights"
_MASK_DATABASE_LABEL = "MAISI candidate-mask database"
_LABEL_DICT_LABEL = "MAISI mask label remap (configs/label_dict_124_to_132.json)"
_SIZE_DATABASE_LABEL = "anatomy-size database (datasets/all_anatomy_size_conditions.json)"

CT_MODEL: Final[ModelDeclaration] = {
    "id": "mlx-generate-ctmr-ct",
    "label": "NV-Generate CT",
    "task": "generation",
    "run": "mlx_generate_ctmr.medmlx:run",
    "validate_arguments": "mlx_generate_ctmr.medmlx:validate_arguments",
    "summary": (
        "Synthetic CT and its MAISI label map, from a supplied MAISI label mask or "
        "from requested anatomy with optional size controls."
    ),
    # The names output_label_table writes for the label maps.
    "labels": {str(item.value): item.name for item in MAISI_LABELS if item.value != 0},
    # README: fast-fp32 paired run at 256³ (mask generation is the highest stage;
    # CT from a mask peaks at 8.1 GB), in decimal GB.
    "peak_memory_gb": 8.58,
    "example_arguments": {
        "output_dir": "synthetic_ct",
        "anatomy": ["pancreas"],
        "anatomy_size": {"pancreas": 0.3},
    },
}
MR_MODEL: Final[ModelDeclaration] = {
    "id": "mlx-generate-ctmr-mr",
    "label": "NV-Generate MR",
    "task": "generation",
    "run": "mlx_generate_ctmr.medmlx:run",
    "validate_arguments": "mlx_generate_ctmr.medmlx:validate_arguments",
    "summary": (
        "Synthetic image-only MRI from NVIDIA's general MR model, without a label map. "
        "The default grid is a T1 brain field of view and generates head MRI; it accepts "
        "T1 and unspecified contrast. Use MR-Brain for brain T2, FLAIR, MRA or SWI."
    ),
    # README: default MR at 128x256x256, in decimal GB.
    "peak_memory_gb": 7.46,
    "example_arguments": {
        "output_dir": "synthetic_mr",
    },
}
MR_BRAIN_MODEL: Final[ModelDeclaration] = {
    "id": "mlx-generate-ctmr-mr-brain",
    "label": "NV-Generate MR-Brain",
    "task": "generation",
    "run": "mlx_generate_ctmr.medmlx:run",
    "validate_arguments": "mlx_generate_ctmr.medmlx:validate_arguments",
    "summary": (
        "Synthetic image-only brain MRI (T1, T2, FLAIR, MRA or SWI, optionally "
        "skull-stripped), without a label map."
    ),
    # README: fast-fp32 guided MR-Brain at 256x256x128, in decimal GB.
    "peak_memory_gb": 7.02,
    "example_arguments": {
        "output_dir": "synthetic_mr_brain",
        "modality": "mri_t2",
    },
}

type _PathArg = str | PathLike[str]
type ConfigurationName = Literal["ct", "mr", "mr-brain"]
type ModelId = Literal["mlx-generate-ctmr-ct", "mlx-generate-ctmr-mr", "mlx-generate-ctmr-mr-brain"]

# Each MedMLX model ID selects one NV-Generate configuration.
CONFIGURATIONS: Final[dict[str, ConfigurationName]] = {
    "mlx-generate-ctmr-ct": "ct",
    "mlx-generate-ctmr-mr": "mr",
    "mlx-generate-ctmr-mr-brain": "mr-brain",
}
type GuidanceExecution = Literal["batched", "sequential"]
type GenerationMode = Literal["from_mask", "paired", "image"]


@dataclass(frozen=True, slots=True)
class _Options:
    """Validated, normalized run options shared by the CT from-mask and paired paths."""

    generation_mode: str
    anatomy: tuple[str, ...]
    anatomy_size: tuple[NvGenerateAnatomySize, ...]
    seed: int
    num_inference_steps: int | None
    mask_generation_num_inference_steps: int | None
    sliding_window_size: tuple[int, int, int] | None
    sliding_window_overlap: float | None
    autoencoder_tp_num_splits: int | None
    body_regions: tuple[str, ...] = ()
    geometry: MaskGeometry | None = None


@dataclass(frozen=True, slots=True)
class SeedLineage:
    """Stable child seeds derived from one root seed (see ``derive_seed_lineage``).

    ``mask`` seeds mask generation (or archive selection and augmentation) and ``ct``
    seeds the CT stage. ``pet`` is derived for a downstream PET stage; nothing in
    this package consumes it, but it is part of the recorded lineage.
    """

    root: int
    mask: int
    ct: int
    pet: int

    def to_payload(self) -> dict[str, int]:
        """Serialize the root and derived generation-stage seeds."""
        return {"root": self.root, "mask": self.mask, "ct": self.ct, "pet": self.pet}


def validate_arguments(
    *,
    model: str,
    modality: str | int | None = None,
    output_size: Sequence[int] | None = None,
    spacing_mm: Sequence[float] | None = None,
    guidance_scale: float | None = None,
    guidance_execution: str = "batched",
    label_map_path: _PathArg | None = None,
    anatomy: Sequence[str] | None = None,
    anatomy_size: Mapping[str, float] | None = None,
    mask_weights_path: _PathArg | None = None,
    mask_label_dict_path: _PathArg | None = None,
    anatomy_size_conditions_path: _PathArg | None = None,
    generation_mode: str | None = None,
    body_regions: Sequence[str] = (),
    mask_database_path: _PathArg | None = None,
    mask_directory: _PathArg | None = None,
    seed: int = 0,
    num_inference_steps: int | None = None,
    mask_generation_num_inference_steps: int | None = None,
    sliding_window_size: Sequence[int] | None = None,
    sliding_window_overlap: float | None = None,
    autoencoder_tp_num_splits: int | None = None,
    overwrite: bool = False,
    ct_intensity_qc: bool | None = None,
    ct_qc_statistics_path: _PathArg | None = None,
    ct_qc_max_attempts: int = 2,
    attention_scratch_bytes: int | None = None,
    precision: str = "fast-fp32",
    **_: object,
) -> None:
    """Validate bound NV-Generate arguments without touching files, weights, or MLX."""
    configuration, _qc = _validate_common_options(
        model=model,
        modality=modality,
        overwrite=overwrite,
        ct_intensity_qc=ct_intensity_qc,
        ct_qc_statistics_path=ct_qc_statistics_path,
        ct_qc_max_attempts=ct_qc_max_attempts,
        attention_scratch_bytes=attention_scratch_bytes,
        precision=precision,
    )
    if configuration == "ct":
        _validate_ct_options(
            guidance_scale=guidance_scale,
            guidance_execution=guidance_execution,
            label_map_path=label_map_path,
            anatomy=anatomy,
            anatomy_size=anatomy_size,
            generation_mode=generation_mode,
            body_regions=body_regions,
            output_size=output_size,
            spacing_mm=spacing_mm,
            seed=seed,
            num_inference_steps=num_inference_steps,
            mask_generation_num_inference_steps=mask_generation_num_inference_steps,
            sliding_window_size=sliding_window_size,
            sliding_window_overlap=sliding_window_overlap,
            autoencoder_tp_num_splits=autoencoder_tp_num_splits,
        )
        return
    _validate_mr_options(
        guidance_scale=guidance_scale,
        guidance_execution=guidance_execution,
        label_map_path=label_map_path,
        anatomy=anatomy,
        anatomy_size=anatomy_size,
        mask_weights_path=mask_weights_path,
        mask_label_dict_path=mask_label_dict_path,
        anatomy_size_conditions_path=anatomy_size_conditions_path,
        generation_mode=generation_mode,
        body_regions=body_regions,
        mask_database_path=mask_database_path,
        mask_directory=mask_directory,
        output_size=output_size,
        spacing_mm=spacing_mm,
        seed=seed,
        num_inference_steps=num_inference_steps,
        mask_generation_num_inference_steps=mask_generation_num_inference_steps,
        sliding_window_size=sliding_window_size,
        sliding_window_overlap=sliding_window_overlap,
        autoencoder_tp_num_splits=autoencoder_tp_num_splits,
    )


def _validate_common_options(
    *,
    model: str,
    modality: str | int | None,
    overwrite: bool,
    ct_intensity_qc: bool | None,
    ct_qc_statistics_path: _PathArg | None,
    ct_qc_max_attempts: int,
    attention_scratch_bytes: int | None,
    precision: str,
) -> tuple[ConfigurationName, bool]:
    """Validate configuration-independent options and return configuration and CT QC flag."""
    configuration = CONFIGURATIONS.get(model)
    if configuration is None:
        raise InvalidInputError(f"model must be one of {', '.join(CONFIGURATIONS)}")
    if attention_scratch_bytes is not None and (
        type(attention_scratch_bytes) is not int or attention_scratch_bytes < 1
    ):
        raise InvalidInputError("attention_scratch_bytes must be a positive integer or None")
    if precision not in PRECISIONS:
        raise InvalidInputError(f"precision must be one of {PRECISIONS}")
    if ct_intensity_qc is not None and type(ct_intensity_qc) is not bool:
        raise InvalidInputError("ct_intensity_qc must be a boolean")
    if type(ct_qc_max_attempts) is not int or ct_qc_max_attempts < 1:
        raise InvalidInputError("ct_qc_max_attempts must be a positive integer")
    qc_enabled = configuration == "ct" if ct_intensity_qc is None else ct_intensity_qc
    if not qc_enabled and (ct_qc_statistics_path is not None or ct_qc_max_attempts != 2):
        raise InvalidInputError(
            "CT QC statistics and attempt settings require ct_intensity_qc=true"
        )
    if qc_enabled and configuration != "ct":
        raise InvalidInputError("CT intensity QC only applies to CT configurations")
    config = get_configuration(configuration)
    config.modality_index(modality)
    if type(overwrite) is not bool:
        raise InvalidInputError("overwrite must be a boolean")
    return configuration, qc_enabled


def _check_mr_mode_controls(
    *,
    label_map_path: _PathArg | None,
    anatomy: Sequence[str] | None,
    anatomy_size: Mapping[str, float] | None,
    mask_weights_path: _PathArg | None,
    mask_label_dict_path: _PathArg | None,
    anatomy_size_conditions_path: _PathArg | None,
    generation_mode: str | None,
    body_regions: Sequence[str],
    mask_database_path: _PathArg | None,
    mask_directory: _PathArg | None,
    mask_generation_num_inference_steps: int | None,
) -> None:
    """Reject CT-only controls and non-image generation modes on MR configurations."""
    if any(
        value is not None
        for value in (
            label_map_path,
            anatomy,
            anatomy_size,
            mask_weights_path,
            mask_label_dict_path,
            anatomy_size_conditions_path,
            mask_generation_num_inference_steps,
            mask_database_path,
            mask_directory,
            body_regions or None,
        )
    ):
        raise InvalidInputError("MR image generation does not accept mask or anatomy controls")
    if generation_mode not in {None, "image"}:
        raise InvalidInputError("MR configurations require generation_mode='image'")


def _validate_mr_options(
    *,
    guidance_scale: float | None,
    guidance_execution: str,
    label_map_path: _PathArg | None,
    anatomy: Sequence[str] | None,
    anatomy_size: Mapping[str, float] | None,
    mask_weights_path: _PathArg | None,
    mask_label_dict_path: _PathArg | None,
    anatomy_size_conditions_path: _PathArg | None,
    generation_mode: str | None,
    body_regions: Sequence[str],
    mask_database_path: _PathArg | None,
    mask_directory: _PathArg | None,
    output_size: Sequence[int] | None,
    spacing_mm: Sequence[float] | None,
    seed: int,
    num_inference_steps: int | None,
    mask_generation_num_inference_steps: int | None,
    sliding_window_size: Sequence[int] | None,
    sliding_window_overlap: float | None,
    autoencoder_tp_num_splits: int | None,
) -> None:
    """Validate pure MR and MR-Brain options without touching files or MLX."""
    _check_mr_mode_controls(
        label_map_path=label_map_path,
        anatomy=anatomy,
        anatomy_size=anatomy_size,
        mask_weights_path=mask_weights_path,
        mask_label_dict_path=mask_label_dict_path,
        anatomy_size_conditions_path=anatomy_size_conditions_path,
        generation_mode=generation_mode,
        body_regions=body_regions,
        mask_database_path=mask_database_path,
        mask_directory=mask_directory,
        mask_generation_num_inference_steps=mask_generation_num_inference_steps,
    )
    if guidance_execution not in {"batched", "sequential"}:
        raise InvalidInputError("guidance_execution must be 'batched' or 'sequential'")
    if guidance_scale is not None:
        if isinstance(cast(object, guidance_scale), bool) or not isinstance(
            cast(object, guidance_scale), int | float
        ):
            raise InvalidInputError("guidance_scale must be a number")
        scale = float(guidance_scale)
        if not math.isfinite(scale) or scale < 0.0:
            raise InvalidInputError("guidance_scale must be a non-negative finite number")
    if type(seed) is not int or seed < 0:
        raise InvalidInputError("NV-Generate seed must be a non-negative integer")
    if num_inference_steps is not None and (
        type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 1000
    ):
        raise InvalidInputError("NV-Generate num_inference_steps must be in 1..1000")
    if autoencoder_tp_num_splits is not None and (
        type(autoencoder_tp_num_splits) is not int
        or autoencoder_tp_num_splits not in {1, 2, 4, 8, 16}
    ):
        raise InvalidInputError("NV-Generate autoencoder_tp_num_splits must be 1, 2, 4, 8, or 16")
    if sliding_window_size is not None:
        if isinstance(cast(object, sliding_window_size), str | bytes) or not isinstance(
            cast(object, sliding_window_size), Sequence
        ):
            raise InvalidInputError("NV-Generate sliding_window_size must be three integers")
        values = tuple(sliding_window_size)
        if len(values) != 3 or any(type(value) is not int for value in values):
            raise InvalidInputError("NV-Generate sliding_window_size must be three integers")
        if any(value <= 0 or value % 16 != 0 for value in values):
            raise InvalidInputError(
                "NV-Generate sliding-window dimensions must be positive multiples of 16"
            )
    if sliding_window_overlap is not None:
        if isinstance(cast(object, sliding_window_overlap), bool) or not isinstance(
            cast(object, sliding_window_overlap), int | float
        ):
            raise InvalidInputError("NV-Generate sliding_window_overlap must be a number")
        overlap = float(sliding_window_overlap)
        if not 0.0 <= overlap < 1.0:
            raise InvalidInputError(
                "NV-Generate sliding_window_overlap must be at least 0 and less than 1"
            )
    if output_size is not None:
        if isinstance(cast(object, output_size), str | bytes) or not isinstance(
            cast(object, output_size), Sequence
        ):
            raise InvalidInputError("output_size must be three positive integers")
        shape = tuple(output_size)
        if len(shape) != 3 or any(type(value) is not int or value <= 0 for value in shape):
            raise InvalidInputError("output_size must be three positive integers")
    if spacing_mm is not None:
        if isinstance(cast(object, spacing_mm), str | bytes) or not isinstance(
            cast(object, spacing_mm), Sequence
        ):
            raise InvalidInputError("spacing_mm must be three positive finite numbers")
        spacing = tuple(spacing_mm)
        if len(spacing) != 3 or any(
            isinstance(cast(object, value), bool)
            or not isinstance(cast(object, value), int | float)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
            for value in spacing
        ):
            raise InvalidInputError("spacing_mm must be three positive finite numbers")


def run(
    *,
    model: ModelId,
    output_dir: _PathArg,
    weights_path: _PathArg | None = None,
    modality: str | int | None = None,
    output_size: Sequence[int] | None = None,
    spacing_mm: Sequence[float] | None = None,
    guidance_scale: float | None = None,
    guidance_execution: GuidanceExecution = "batched",
    label_map_path: _PathArg | None = None,
    anatomy: Sequence[str] | None = None,
    anatomy_size: Mapping[str, float] | None = None,
    mask_weights_path: _PathArg | None = None,
    mask_label_dict_path: _PathArg | None = None,
    anatomy_size_conditions_path: _PathArg | None = None,
    generation_mode: GenerationMode | None = None,
    body_regions: Sequence[str] = (),
    mask_database_path: _PathArg | None = None,
    mask_directory: _PathArg | None = None,
    seed: int = 0,
    num_inference_steps: int | None = None,
    mask_generation_num_inference_steps: int | None = None,
    sliding_window_size: Sequence[int] | None = None,
    sliding_window_overlap: float | None = None,
    autoencoder_tp_num_splits: int | None = None,
    overwrite: bool = False,
    ct_intensity_qc: bool | None = None,
    ct_qc_statistics_path: _PathArg | None = None,
    ct_qc_max_attempts: int = 2,
    attention_scratch_bytes: int | None = None,
    precision: Precision = "fast-fp32",
) -> RunResult[str]:
    """Run NV-Generate for one configuration and write NIfTI outputs.

    ``model`` selects the configuration: ``mlx-generate-ctmr-ct``,
    ``mlx-generate-ctmr-mr`` or ``mlx-generate-ctmr-mr-brain`` (MedMLX passes the
    declared ID). CT dispatches further on ``generation_mode``; arguments marked CT
    below are refused for the MR configurations. A supplied CT mask selects
    ``from_mask`` by default; otherwise CT defaults to ``paired``. MR produces an
    image without a label map.

    For CT, each generated image is checked against per-region median HU
    statistics (``ct_intensity_qc``, on by default). A rejected image is regenerated
    with a derived seed, up to ``ct_qc_max_attempts`` attempts in total (default 2);
    if every attempt is rejected a ``ModelExecutionError`` is raised. Passing
    ``ct_intensity_qc=False`` records an explicit opt-out. CT QC cannot be enabled
    for MR; a statistics override or nondefault attempt count requires enabled QC.

    ``attention_scratch_bytes`` opts into request-scoped query chunk sizing for
    dense self/cross-attention, including every QC retry. It budgets three FP32
    score matrices; weights, Q/K/V, outputs, allocator cache and backend workspace
    are excluded. See ``attention_memory_budget`` for the exact scope. The
    original token-threshold policy remains the default. Under
    ``precision="fast-fp32"`` the image networks' self-attention computes scores block
    by block and needs no budget; mask-generation attention still uses it.

    ``precision`` selects the image UNet/ControlNet/VAE-decoder and paired-mask
    UNet/VAE arithmetic (see ``mlx_generate_ctmr.precision``). ``"fast-fp32"``
    (default) uses native FP32 operations, with M5 split-FP16 neural-accelerator
    kernels where hardware and macOS support them and ordinary MLX GPU
    operations otherwise. It accumulates in a different reduction order and
    decodes without ``autoencoder_tp_num_splits`` splits, which only bound
    memory. ``"fast-fp16"`` uses 1-MMA FP16 NAX convolutions and FP16 NAX flash
    attention while keeping GroupNorm statistics, time/conditioning embeddings,
    scheduler arithmetic, and final UNet/VAE outputs in FP32. ``"source-fp32"``
    keeps the CUDA operation order the seeded references and the retained
    pretrained MR-Brain comparison used, and the mask UNet's generic MLX ops.

    Args:
        output_dir: Directory for generated NIfTI files and associated records.
        model: MedMLX model ID of the configuration, described above.
        weights_path: Optional selected native model folder. Omit to download the
            ``ct``, ``mr`` or ``mr-brain`` subfolder of ``MedMLX/mlx-generate-ctmr``;
            CT also downloads its paired-mask companion folder. Uses
            ``model.safetensors`` with ``vae.``/``unet.`` tensor prefixes
            (also ``controlnet.`` for CT). The UNet must include ``scale_factor``.
            Conversion receipts are not required.
        modality: Modality name or integer index. CT uses "ct". General MR accepts
            "mri" or "mri_t1". MR-Brain accepts "mri_t1", "mri_t2", "mri_flair",
            "mri_mra" or "mri_swi", each with an optional "_skull_stripped" suffix.
            Both MR configurations default to "mri_t1".
        output_size: Requested three-axis voxel shape for CT paired or MR generation.
            CT from-mask takes its shape from the mask and rejects this argument.
        spacing_mm: Requested voxel spacing in mm for CT paired or MR generation.
            CT from-mask takes spacing from the mask and rejects this argument.
        guidance_scale: MR classifier-free guidance scale; rejected for CT.
        guidance_execution: ``"batched"`` (default) or lower-memory ``"sequential"`` for MR.
        label_map_path: CT from-mask input NIfTI (``.nii`` or ``.nii.gz``) with MAISI
            labels 0..132 and required body-envelope label 200.
        anatomy: Canonical MAISI names to retain in CT paired output; required for
            paired mode and rejected for from-mask and MR.
        anatomy_size: CT paired size controls keyed by selected anatomy, with scales
            0..1 or -1. A nonempty mapping selects learned mask generation with
            the managed weights. Without it, paired CT needs a separate mask
            archive supplied via mask_database_path and mask_directory.
            Unspecified slots, including tumors, come from the selected source
            database row, so a mask can contain a tumor that was not requested.
        mask_weights_path: Native mask UNet and VAE directory for learned paired CT.
            Automatic CT downloads use the managed root's ``mask`` folder beside
            ``ct``. With explicit local weights, ``<weights_path>/mask`` is used
            when present. An explicit value overrides discovery.
            Uses mask-generation ``model.safetensors`` with ``unet.``/``vae.`` prefixes.
            The UNet must include ``scale_factor``; no conversion receipt is required.
        mask_label_dict_path: Source label-remapping JSON for learned paired CT.
        anatomy_size_conditions_path: Source anatomy-size database for learned paired CT.
        generation_mode: CT ``from_mask`` or ``paired``; MR accepts ``image`` or None.
        body_regions: Body-region filters for archive-based paired CT; cannot be
            combined with anatomy-size controls.
        mask_database_path: Candidate-mask database for archive-based paired CT.
        mask_directory: Directory containing the candidate masks for archive-based paired CT.
        seed: Nonnegative root seed; paired CT derives separate mask and CT seeds.
        num_inference_steps: Image-generation steps, 1..1000; None uses the default.
        mask_generation_num_inference_steps: Mask-generation steps, 1..1000; not
            accepted for CT from-mask or MR.
        sliding_window_size: Three positive multiples of 16 for latent decoding,
            or None for the configuration default.
        sliding_window_overlap: Decoder window overlap in [0, 1), or None for the default.
        autoencoder_tp_num_splits: Decoder split count 1, 2, 4, 8 or 16, or None for default.
        overwrite: Allow existing output files to be replaced.
        ct_intensity_qc: Enable or disable CT intensity QC; None enables it for CT.
        ct_qc_statistics_path: Optional CT QC statistics file; requires enabled CT QC.
        ct_qc_max_attempts: Maximum positive number of CT generation attempts, default 2.
        attention_scratch_bytes: Optional positive byte budget for attention score
            matrices, with exclusions described above.
        precision: ``"fast-fp32"`` (default), ``"fast-fp16"``, or ``"source-fp32"``.

    Returns ``{"outputs": {role: absolute posix path}, "artifacts": {role: ...},
    "details": {...}}``. The details record seeds, shapes, dtypes, timings, peak
    MLX memory and the upstream and weight pins. Outputs are synthetic and need
    human review.

    ``artifacts`` describes every output role. All NIfTI files are in
    ``image_physical`` space on a generated or reoriented grid, so none sets
    ``grid_of``. ``image`` is a ``synthetic_image`` (CT in ``HU``; MR
    has no units). The CT label maps (``target_mask``, ``prepared_mask``,
    ``conditioning_mask``, ``generated_mask``) are ``label_map`` artifacts whose
    labels are the nonzero MAISI values that file contains, named from the MAISI
    label table. ``mask_qc``, ``conditioning_mask_qc``, ``stage_mask_qc`` and
    ``ct_intensity_qc`` are ``report`` JSON receipts.

    Raises:
        InvalidInputError: If an argument is invalid or an output exists and
            ``overwrite`` is false.
        AssetNotReadyError: If converted weights or reference files are missing or
            do not match the pinned catalog.
        MissingDependencyError: If MLX or its Metal GPU is unavailable.
        ModelExecutionError: If generation fails or every CT QC attempt is rejected.
    """

    configuration, qc_enabled = _validate_common_options(
        model=model,
        modality=modality,
        overwrite=overwrite,
        ct_intensity_qc=ct_intensity_qc,
        ct_qc_statistics_path=ct_qc_statistics_path,
        ct_qc_max_attempts=ct_qc_max_attempts,
        attention_scratch_bytes=attention_scratch_bytes,
        precision=precision,
    )
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise InvalidInputError(f"output_dir is not a directory: {output}")
    statistics = None
    planned_outputs = [output]
    if qc_enabled:
        from mlx_generate_ctmr.ct_qc import attempt_directory, load_ct_statistics

        try:
            statistics = load_ct_statistics(
                None if ct_qc_statistics_path is None else Path(ct_qc_statistics_path)
            )
        except (OSError, ValueError) as error:
            raise InvalidInputError(f"Invalid CT QC statistics: {error}") from error
        # Each QC attempt writes its own outputs; refuse any conflict before the first.
        planned_outputs = [attempt_directory(output, index) for index in range(ct_qc_max_attempts)]
    image_request: ImageRequest | None = None
    prevalidated_ct: tuple[_Options, Path | None] | None = None
    # Check every argument before downloading weights, so a typo fails at once.
    if configuration == "ct":
        options, resolved_mask = _check_ct_request(
            guidance_scale=guidance_scale,
            guidance_execution=guidance_execution,
            label_map_path=label_map_path,
            anatomy=anatomy,
            anatomy_size=anatomy_size,
            generation_mode=generation_mode,
            body_regions=body_regions,
            output_size=output_size,
            spacing_mm=spacing_mm,
            seed=seed,
            num_inference_steps=num_inference_steps,
            mask_generation_num_inference_steps=mask_generation_num_inference_steps,
            sliding_window_size=sliding_window_size,
            sliding_window_overlap=sliding_window_overlap,
            autoencoder_tp_num_splits=autoencoder_tp_num_splits,
        )
        for directory in planned_outputs:
            _refuse_ct_outputs(directory, resolved_mask, overwrite=overwrite)
        _check_supplied_ct_assets(
            options,
            mask_weights_path=mask_weights_path,
            mask_label_dict_path=mask_label_dict_path,
            anatomy_size_conditions_path=anatomy_size_conditions_path,
            mask_database_path=mask_database_path,
            mask_directory=mask_directory,
        )
        prevalidated_ct = (options, resolved_mask)
    else:
        from mlx_generate_ctmr.image_runner import check_image_request

        _check_mr_mode_controls(
            label_map_path=label_map_path,
            anatomy=anatomy,
            anatomy_size=anatomy_size,
            mask_weights_path=mask_weights_path,
            mask_label_dict_path=mask_label_dict_path,
            anatomy_size_conditions_path=anatomy_size_conditions_path,
            generation_mode=generation_mode,
            body_regions=body_regions,
            mask_database_path=mask_database_path,
            mask_directory=mask_directory,
            mask_generation_num_inference_steps=mask_generation_num_inference_steps,
        )
        image_request = check_image_request(
            output_dir=output,
            configuration=configuration,
            modality=modality,
            output_size=output_size,
            spacing_mm=spacing_mm,
            guidance_scale=guidance_scale,
            guidance_execution=guidance_execution,
            seed=seed,
            num_inference_steps=num_inference_steps,
            sliding_window_size=sliding_window_size,
            sliding_window_overlap=sliding_window_overlap,
            autoencoder_tp_num_splits=autoencoder_tp_num_splits,
            overwrite=overwrite,
        )

    from medmlx_core.weights import model_folder, weights_revision

    folder = model_folder(model, weights_path)
    managed_root = folder.parent if weights_path is None else None
    weights_path = folder
    if configuration == "ct":
        # Managed downloads keep mask/ beside the selected ct/ folder; explicit
        # local model folders can instead contain mask/ themselves.
        if mask_weights_path is None:
            for candidate in (
                folder / "mask",
                None if managed_root is None else managed_root / "mask",
            ):
                if candidate is not None and candidate.is_dir():
                    mask_weights_path = candidate
                    break
        if mask_label_dict_path is None:
            mask_label_dict_path = _bundle_asset(folder, "label_dict_124_to_132.json", "configs")
        if anatomy_size_conditions_path is None:
            anatomy_size_conditions_path = _bundle_asset(
                folder,
                "all_anatomy_size_conditions.json",
                "datasets",
            )
        if mask_database_path is None:
            for filename in (
                "database.json",
                "candidate_masks_flexible_size_and_spacing_4000.json",
                "candidate_masks_flexible_size_and_spacing_3000.json",
            ):
                mask_database_path = _bundle_asset(folder, filename, "datasets")
                if mask_database_path is not None:
                    break
        if mask_directory is None:
            for candidate in (
                folder / "masks",
                folder / "all_masks_flexible_size_and_spacing_4000",
                folder / "datasets" / "all_masks_flexible_size_and_spacing_4000",
            ):
                if candidate.is_dir():
                    mask_directory = candidate
                    break

    def attempt(attempt_output: Path, attempt_seed: int) -> RunResult[str]:
        """One generation attempt under the chosen precision and attention budget, annotated
        with model id and weights revision.
        """
        context = (
            attention_memory_budget(attention_scratch_bytes)
            if attention_scratch_bytes is not None
            else nullcontext()
        )
        try:
            with context, precision_mode(precision):
                result = _run_once(
                    output_dir=attempt_output,
                    seed=attempt_seed,
                    weights_path=weights_path,
                    configuration=configuration,
                    modality=modality,
                    output_size=output_size,
                    spacing_mm=spacing_mm,
                    guidance_scale=guidance_scale,
                    guidance_execution=guidance_execution,
                    label_map_path=label_map_path,
                    anatomy=anatomy,
                    anatomy_size=anatomy_size,
                    mask_weights_path=mask_weights_path,
                    mask_label_dict_path=mask_label_dict_path,
                    anatomy_size_conditions_path=anatomy_size_conditions_path,
                    generation_mode=generation_mode,
                    body_regions=body_regions,
                    mask_database_path=mask_database_path,
                    mask_directory=mask_directory,
                    num_inference_steps=num_inference_steps,
                    mask_generation_num_inference_steps=mask_generation_num_inference_steps,
                    sliding_window_size=sliding_window_size,
                    sliding_window_overlap=sliding_window_overlap,
                    autoencoder_tp_num_splits=autoencoder_tp_num_splits,
                    overwrite=overwrite,
                    _prevalidated_ct=prevalidated_ct,
                    _prevalidated_image=image_request,
                )
        finally:
            _release_mlx_cache()
        if attention_scratch_bytes is not None:
            result["details"]["attention_scratch_bytes"] = attention_scratch_bytes
        result["details"]["precision"] = precision
        result["details"]["model_id"] = model
        result["details"]["weights_revision"] = weights_revision(folder)
        return result

    if statistics is None:
        result = attempt(output, seed)
        if configuration == "ct":
            result["details"]["ct_intensity_qc"] = {
                "verdict": "disabled",
                "explicit_opt_out": ct_intensity_qc is False,
            }
        return result
    from mlx_generate_ctmr.ct_qc import generate_with_ct_qc

    return generate_with_ct_qc(
        attempt, output=output, seed=seed, statistics=statistics, max_attempts=ct_qc_max_attempts
    )


_UNLIMITED = -1


def _cache_limit_override() -> int | None:
    """Return the override in bytes, ``_UNLIMITED`` for off, or None when unset."""
    raw = os.environ.get(CACHE_LIMIT_VARIABLE)
    if raw is None or not raw.strip():
        return None
    text = raw.strip().casefold()
    if text in {"off", "unlimited", "none"}:
        return _UNLIMITED
    if not (text.isascii() and text.isdigit()):
        raise InvalidInputError(
            f"{CACHE_LIMIT_VARIABLE} must be a non-negative integer (MiB) or "
            f"'unlimited'; got {raw!r}"
        )
    return int(text) << 20


@contextmanager
def bounded_stage_cache_limit(
    mx: MlxRuntime, *, default_bytes: int | None = None
) -> Generator[None]:
    """Cap MLX's free-buffer cache for one generation stage, never above the caller's cap.

    Freed buffers from earlier networks are then returned before the VAE loads.
    ``MEDMLX_MLX_CACHE_LIMIT_MB`` (non-negative MiB, or ``off``/``unlimited``/``none``)
    is parsed as ``medmlx_core.runtime.apply_default_cache_limit`` does and, when
    set, replaces the default; otherwise the default is
    ``recommended_cache_limit_bytes()``. The stage limit is applied only if it
    is stricter than the limit already in force (``import_mlx`` applies the same
    default), so a stricter caller limit is never raised. The prior limit is
    restored on exit.
    """
    if default_bytes is None:
        target = _cache_limit_override()
        if target is None:
            target = recommended_cache_limit_bytes()
    else:
        target = default_bytes
    if target == _UNLIMITED:
        yield
        return
    previous = mx.set_cache_limit(target)
    if previous < target:
        mx.set_cache_limit(previous)
    try:
        yield
    finally:
        mx.set_cache_limit(previous)


def _release_mlx_cache() -> None:
    """Return MLX's cached buffers to the system after a generation attempt.

    MLX keeps freed buffers for reuse, by default up to its memory limit, so a
    process that runs several generations keeps every finished run's buffers:
    seven runs in one process reached a 97 GB footprint on a 128 GB Mac while
    each run's MLX peak was about 10 GiB. MLX is touched only if it was
    imported, so a missing MLX error from the run is not replaced.
    """
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None:
        cast("MlxRuntime", mlx_core).clear_cache()


def _run_once(
    *,
    output_dir: _PathArg,
    weights_path: _PathArg,
    configuration: ConfigurationName = "ct",
    modality: str | int | None = None,
    output_size: Sequence[int] | None = None,
    spacing_mm: Sequence[float] | None = None,
    guidance_scale: float | None = None,
    guidance_execution: GuidanceExecution = "batched",
    label_map_path: _PathArg | None = None,
    anatomy: Sequence[str] | None = None,
    anatomy_size: Mapping[str, float] | None = None,
    mask_weights_path: _PathArg | None = None,
    mask_label_dict_path: _PathArg | None = None,
    anatomy_size_conditions_path: _PathArg | None = None,
    generation_mode: GenerationMode | None = None,
    body_regions: Sequence[str] = (),
    mask_database_path: _PathArg | None = None,
    mask_directory: _PathArg | None = None,
    seed: int = 0,
    num_inference_steps: int | None = None,
    mask_generation_num_inference_steps: int | None = None,
    sliding_window_size: Sequence[int] | None = None,
    sliding_window_overlap: float | None = None,
    autoencoder_tp_num_splits: int | None = None,
    overwrite: bool = False,
    _prevalidated_ct: tuple[_Options, Path | None] | None = None,
    _prevalidated_image: ImageRequest | None = None,
) -> RunResult[str]:
    """Generate a synthetic CT and its MAISI label map on the MLX Metal GPU.

    ``configuration='mr'`` or ``'mr-brain'`` instead generates one image without
    labels (``generation_mode='image'``). ``modality`` is an upstream name or index;
    omitted, it defaults to T1 (9). ``output_size``, ``spacing_mm`` and
    ``guidance_scale`` default to the pinned variant JSON. MR weights contain VAE
    and UNet tensors in ``model.safetensors``. The output is
    int16 MR intensity on a diagonal RAS affine, without an upper intensity clip.

    ``from_mask`` (the default when ``label_map_path`` is given) renders a CT from a 3D
    MAISI label NIfTI with labels 0..132 plus body label 200, at 256x256x128 or
    256x256x256. The mask is reoriented to its closest canonical RAS grid
    (``input_mask_ras.nii.gz``), and the CT and label map are written on that grid:
    the input's voxels with permuted or flipped axes and the matching affine.
    Background enclosed by the body in an axial slice is filled with label 200
    before conditioning.

    ``paired`` (the default otherwise) generates a learned mask when size controls
    are supplied, or selects and augments a mask from ``mask_database_path`` and
    ``mask_directory`` otherwise. Anatomy selections use canonical MAISI names;
    size scales are 0..1 or -1, with at most one controlled tumor. Archive selection
    accepts ``body_regions``. Requested output geometry defaults to 256x256x256 at
    1.5 mm and is resampled with nearest-neighbor spacing and centered crop/pad.
    Delivered labels keep requested anatomy and fold other anatomy into body 200.

    For CT, ``weights_path`` contains VAE, UNet and ControlNet tensors in
    ``model.safetensors``. Learned paired runs also need ``mask_weights_path``
    with mask-generation ``model.safetensors``, the source
    ``configs/label_dict_124_to_132.json`` as ``mask_label_dict_path``, and
    ``datasets/all_anatomy_size_conditions.json`` as ``anatomy_size_conditions_path``.
    Archive-based paired runs instead require the mask database and directory.

    ``seed`` seeds the from-mask latent; a paired run derives distinct mask and CT
    seeds from it. Inference steps are 1..1000; defaults are 30 rflow steps and
    1000 mask DDPM steps. Every output requires human review and is not ground truth.
    """

    if _prevalidated_image is not None:
        from mlx_generate_ctmr.image_runner import run_image

        return run_image(_prevalidated_image, weights_path=weights_path)
    config = get_configuration(configuration)
    config.modality_index(modality)
    if config.name is not Configuration.CT:
        from mlx_generate_ctmr.image_runner import check_image_request, run_image

        request = check_image_request(
            output_dir=output_dir,
            configuration=configuration,
            modality=modality,
            output_size=output_size,
            spacing_mm=spacing_mm,
            guidance_scale=guidance_scale,
            guidance_execution=guidance_execution,
            seed=seed,
            num_inference_steps=num_inference_steps,
            sliding_window_size=sliding_window_size,
            sliding_window_overlap=sliding_window_overlap,
            autoencoder_tp_num_splits=autoencoder_tp_num_splits,
            overwrite=overwrite,
        )
        return run_image(request, weights_path=weights_path)
    output = Path(output_dir).expanduser().resolve()
    if _prevalidated_ct is None:
        options, resolved_mask = _check_ct_request(
            guidance_scale=guidance_scale,
            guidance_execution=guidance_execution,
            label_map_path=label_map_path,
            anatomy=anatomy,
            anatomy_size=anatomy_size,
            generation_mode=generation_mode,
            body_regions=body_regions,
            output_size=output_size,
            spacing_mm=spacing_mm,
            seed=seed,
            num_inference_steps=num_inference_steps,
            mask_generation_num_inference_steps=mask_generation_num_inference_steps,
            sliding_window_size=sliding_window_size,
            sliding_window_overlap=sliding_window_overlap,
            autoencoder_tp_num_splits=autoencoder_tp_num_splits,
        )
        _refuse_ct_outputs(output, resolved_mask, overwrite=overwrite)
    else:
        validated, resolved_mask = _prevalidated_ct
        # The validated request holds the root seed. QC retries supply a new
        # one for both direct CT sampling and the paired mask/CT lineage.
        options = replace(validated, seed=seed)
    weights_dir = require_weights_dir(
        weights_path,
        networks=_CT_NETWORKS,
        catalog=load_catalog(),
        label="NV-Generate-CT from-mask weights",
        hint=_CT_WEIGHTS_HINT,
    )
    if resolved_mask is None:
        if not options.anatomy_size:
            database = _require_asset_file(
                _required_argument(mask_database_path, "mask_database_path", "archive paired"),
                label=_MASK_DATABASE_LABEL,
            )
            directory = (
                Path(_required_argument(mask_directory, "mask_directory", "archive paired"))
                .expanduser()
                .resolve()
            )
            return _run_archive_paired(output, weights_dir, database, directory, options)
        mask_weights_dir = require_weights_dir(
            _required_argument(mask_weights_path, "mask_weights_path", "paired"),
            networks=_MASK_NETWORKS,
            catalog=load_mask_catalog(),
            label=_MASK_WEIGHTS_LABEL,
            hint=_MASK_WEIGHTS_HINT,
        )
        label_dict = _require_asset_file(
            _required_argument(mask_label_dict_path, "mask_label_dict_path", "paired"),
            label=_LABEL_DICT_LABEL,
        )
        size_database = _require_asset_file(
            _required_argument(
                anatomy_size_conditions_path, "anatomy_size_conditions_path", "paired"
            ),
            label=_SIZE_DATABASE_LABEL,
        )
        return _run_paired(
            output=output,
            weights_dir=weights_dir,
            mask_weights_dir=mask_weights_dir,
            label_dict_path=label_dict,
            size_database_path=size_database,
            options=options,
        )
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    stage = _run_from_mask(
        output=output,
        weights_dir=weights_dir,
        mask_path=resolved_mask,
        options=options,
        seed=options.seed,
    )
    details: JsonObject = {
        **stage["details"],
        "generation_mode": "from_mask",
        "input": {"mask": resolved_mask.as_posix()},
        "options": options_payload(options),
        "started_at": started_at.isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - started, 4),
    }
    return {
        "outputs": _posix(stage["outputs"]),
        "artifacts": stage["artifacts"],
        "details": details,
    }


def _validate_ct_options(
    *,
    guidance_scale: float | None,
    guidance_execution: str,
    label_map_path: _PathArg | None,
    anatomy: Sequence[str] | None,
    anatomy_size: Mapping[str, float] | None,
    generation_mode: str | None,
    body_regions: Sequence[str],
    output_size: Sequence[int] | None,
    spacing_mm: Sequence[float] | None,
    seed: int,
    num_inference_steps: int | None,
    mask_generation_num_inference_steps: int | None,
    sliding_window_size: Sequence[int] | None,
    sliding_window_overlap: float | None,
    autoencoder_tp_num_splits: int | None,
) -> _Options:
    """Validate pure CT options without checking files on disk."""
    if guidance_scale is not None:
        raise InvalidInputError("CT ControlNet inference does not use classifier-free guidance")
    if guidance_execution != "batched":
        raise InvalidInputError("sequential guidance_execution only applies to MR configurations")
    mode = generation_mode or ("from_mask" if label_map_path is not None else "paired")
    options = parse_options(
        generation_mode=mode,
        anatomy=() if anatomy is None else anatomy,
        anatomy_size=anatomy_size,
        seed=seed,
        num_inference_steps=num_inference_steps,
        mask_generation_num_inference_steps=mask_generation_num_inference_steps,
        sliding_window_size=sliding_window_size,
        sliding_window_overlap=sliding_window_overlap,
        autoencoder_tp_num_splits=autoencoder_tp_num_splits,
    )
    options = _with_mask_geometry(options, body_regions, output_size, spacing_mm)
    if options.generation_mode == "paired":
        if label_map_path is not None:
            raise InvalidInputError("paired generation does not accept label_map_path")
        return options
    if label_map_path is None:
        raise InvalidInputError("generation_mode='from_mask' requires label_map_path")
    return options


def _check_ct_request(
    *,
    guidance_scale: float | None,
    guidance_execution: str,
    label_map_path: _PathArg | None,
    anatomy: Sequence[str] | None,
    anatomy_size: Mapping[str, float] | None,
    generation_mode: str | None,
    body_regions: Sequence[str],
    output_size: Sequence[int] | None,
    spacing_mm: Sequence[float] | None,
    seed: int,
    num_inference_steps: int | None,
    mask_generation_num_inference_steps: int | None,
    sliding_window_size: Sequence[int] | None,
    sliding_window_overlap: float | None,
    autoencoder_tp_num_splits: int | None,
) -> tuple[_Options, Path | None]:
    """Validate the CT options and return them with the resolved from-mask input.

    The mask is ``None`` for paired generation. Reads no weights and writes nothing.

    Raises:
        InvalidInputError: If an option is invalid or conflicts with the mode, or the
            from-mask input is missing or not a NIfTI file.
    """
    options = _validate_ct_options(
        guidance_scale=guidance_scale,
        guidance_execution=guidance_execution,
        label_map_path=label_map_path,
        anatomy=anatomy,
        anatomy_size=anatomy_size,
        generation_mode=generation_mode,
        body_regions=body_regions,
        output_size=output_size,
        spacing_mm=spacing_mm,
        seed=seed,
        num_inference_steps=num_inference_steps,
        mask_generation_num_inference_steps=mask_generation_num_inference_steps,
        sliding_window_size=sliding_window_size,
        sliding_window_overlap=sliding_window_overlap,
        autoencoder_tp_num_splits=autoencoder_tp_num_splits,
    )
    if label_map_path is None:
        return options, None
    resolved_mask = Path(label_map_path).expanduser().resolve()
    if not resolved_mask.is_file():
        raise InvalidInputError(f"Missing MAISI mask: {resolved_mask}")
    if not resolved_mask.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError("MAISI label_map_path must be a .nii or .nii.gz NIfTI file")
    return options, resolved_mask


def _refuse_ct_outputs(output: Path, mask: Path | None, *, overwrite: bool) -> None:
    """Refuse a file ``output``, an output that would replace ``mask``, and existing outputs.

    ``mask`` is the from-mask input, or ``None`` for paired generation.
    """
    if output.exists() and not output.is_dir():
        raise InvalidInputError(f"output_dir is not a directory: {output}")
    outputs = _paired_outputs(output) if mask is None else _from_mask_outputs(output)
    if mask in outputs.values():
        raise InvalidInputError("NV-Generate-CT outputs must not overwrite the input mask")
    refuse_existing(output, outputs, overwrite=overwrite)


def _check_supplied_ct_assets(
    options: _Options,
    *,
    mask_weights_path: _PathArg | None,
    mask_label_dict_path: _PathArg | None,
    anatomy_size_conditions_path: _PathArg | None,
    mask_database_path: _PathArg | None,
    mask_directory: _PathArg | None,
) -> None:
    """Check the paired-CT assets the caller supplied; omitted ones come with the weights.

    Raises:
        AssetNotReadyError: If supplied mask weights or a supplied asset file is missing.
        InvalidInputError: If a supplied ``mask_directory`` is not a directory.
    """
    if options.generation_mode != "paired":
        return
    if options.anatomy_size:
        if mask_weights_path is not None:
            require_weights_dir(
                mask_weights_path,
                networks=_MASK_NETWORKS,
                catalog=load_mask_catalog(),
                label=_MASK_WEIGHTS_LABEL,
                hint=_MASK_WEIGHTS_HINT,
            )
        if mask_label_dict_path is not None:
            _require_asset_file(mask_label_dict_path, label=_LABEL_DICT_LABEL)
        if anatomy_size_conditions_path is not None:
            _require_asset_file(anatomy_size_conditions_path, label=_SIZE_DATABASE_LABEL)
        return
    if mask_database_path is not None:
        _require_asset_file(mask_database_path, label=_MASK_DATABASE_LABEL)
    if mask_directory is not None and not Path(mask_directory).expanduser().is_dir():
        raise InvalidInputError(f"mask_directory is not a directory: {mask_directory}")


def _run_from_mask(
    *,
    output: Path,
    weights_dir: Path,
    mask_path: Path,
    options: _Options,
    seed: int,
    output_anatomy: Sequence[str] = (),
    mask_from_model: bool = False,
) -> RunResult[Path]:
    """Run one explicit-MLX from-mask job and write the canonical CT/label pair.

    Supplied masks get an axial body-envelope hole fill before conditioning. A
    mask from the learned model (``mask_from_model``) is used unchanged, as the
    pinned source does: on the seed-0 capture the fill accounted for nearly all
    mask disagreement with upstream.
    """

    vae_ctor = cast("VaeConstructor", dict(PRODUCTION_VAE_CONSTRUCTOR))
    if options.autoencoder_tp_num_splits is not None:
        vae_ctor["num_splits"] = int(options.autoencoder_tp_num_splits)
    roi = options.sliding_window_size or DEFAULT_ROI_SIZE
    overlap = (
        DEFAULT_OVERLAP
        if options.sliding_window_overlap is None
        else options.sliding_window_overlap
    )
    prepared = output / _PREPARED_MASK
    try:
        mask_data, mask_affine, mask_facts = _read_maisi_mask(mask_path)
        try:
            require_supported_production_shape(mask_facts["shape"])
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc
    except InvalidInputError as exc:
        if mask_from_model:
            raise ModelExecutionError(f"NV-Generate-CT MLX failed: {exc}") from exc
        raise
    # Write only an accepted mask: a rejected one must leave no output that
    # blocks a corrected rerun into the same directory.
    label = np.asarray(mask_data, dtype=np.int16)[None, None, ...]
    raw_spacing = mask_facts["spacing"]
    spacing_mm = (float(raw_spacing[0]), float(raw_spacing[1]), float(raw_spacing[2]))
    affine = mask_affine
    publish({
        prepared: lambda staged: write_volume(
            staged, mask_data, mask_affine, dtype=mask_data.dtype.type
        )
    })
    started = time.perf_counter()
    try:
        validate_write_and_require_maisi_mask(
            output / _MASK_QC,
            label[0, 0],
            spacing=spacing_mm,
            orientation=("R", "A", "S"),
        )
        if mask_from_model:
            mask_preprocessing: JsonObject = {"recipe": "none", "filled_voxels": 0}
        else:
            original_background = label == 0
            label[0, 0] = fill_label_envelope_holes(label[0, 0], slice_axis=2, body_label=200)
            mask_preprocessing = {
                "recipe": "axial_body_envelope_holes",
                "filled_voxels": int(np.count_nonzero(original_background & (label != 0))),
            }
        mx = import_mlx()
        host = probe_mlx_runtime()
        default_device = mlx_default_device_name(mx)
        from mlx_generate_ctmr.fast_fp32 import drop_packed_weights

        vae_weights: dict[str, Array] = {}
        with bounded_stage_cache_limit(mx):
            mx.reset_peak_memory()
            try:
                sampled, diffusion_load_s = _sample_owned_ct_latent(
                    weights_dir, mx, label, spacing_mm, affine=affine, seed=seed, options=options,
                )
                mx.clear_cache()
                scale_factor = sampled.scale_factor
                load_started = time.perf_counter()
                vae_weights, _ = _load_ct_network(weights_dir, mx, "vae")
                mx.eval(*vae_weights.values())
                vae_load_s = time.perf_counter() - load_started
                load_s = diffusion_load_s + vae_load_s
                result = decode_ct_latent_ncdhw(
                    sampled, vae_weights=vae_weights, vae_constructor=vae_ctor,
                    mx=mx, roi=roi, overlap=overlap,
                )
            finally:
                drop_packed_weights(vae_weights.values())
        export_started = time.perf_counter()
        hu_host = np.asarray(result.hu, dtype=np.float32)
        export_labels = label
        if output_anatomy:
            # Source paired CT conditions on the full map and selects labels only for delivery.
            selected = select_canonical_mask_labels_ncdhw(
                mx.array(label, dtype=mx.int32),
                anatomy=output_anatomy,
                mx=mx,
            )
            export_labels = np.asarray(selected, dtype=np.int16)
        facts = _validate_output_arrays(
            hu_host[0, 0],
            affine,
            export_labels[0, 0],
            affine,
            expected_label_dtype=str(mask_data.dtype),
        )
        ct_target = output / _SYNTHETIC_CT
        label_target = output / _SYNTHETIC_LABEL
        publish({
            ct_target: lambda staged: write_volume(staged, hu_host[0, 0], affine, dtype=np.float32),
            label_target: lambda staged: write_volume(
                staged, export_labels[0, 0], affine, dtype=mask_data.dtype.type
            ),
        })
        export_s = time.perf_counter() - export_started
        elapsed_s = round(time.perf_counter() - started, 4)
        peak_memory_bytes = mx.get_peak_memory()
    except (AssetNotReadyError, MissingDependencyError):
        raise
    except InvalidInputError as exc:
        if mask_from_model:
            raise ModelExecutionError(f"NV-Generate-CT MLX failed: {exc}") from exc
        raise
    except _RUNTIME_ERRORS as exc:
        raise ModelExecutionError(f"NV-Generate-CT MLX failed: {exc}") from exc
    return {
        "outputs": {
            "image": output / _SYNTHETIC_CT,
            "target_mask": output / _SYNTHETIC_LABEL,
            "prepared_mask": prepared,
            "mask_qc": output / _MASK_QC,
        },
        "artifacts": {
            "image": artifact(
                kind="synthetic_image", coordinate_space="image_physical", units="HU"
            ),
            "target_mask": _label_map_artifact(facts["labels"]),
            "prepared_mask": _label_map_artifact(mask_facts["labels"]),
            "mask_qc": _report_artifact(),
        },
        "details": {
            "model_id": MODEL_ID,
            "seed": seed,
            "num_inference_steps": result.num_inference_steps,
            "scale_factor": scale_factor,
            "mask_preprocessing": mask_preprocessing,
            "input_mask": {
                "shape": mask_facts["shape"],
                "spacing_mm": mask_facts["spacing"],
                "labels": mask_facts["labels"],
            },
            "output_kind_by_role": {
                "image": "synthetic_image",
                "target_mask": "label_map",
            },
            "output_shape_by_role": {
                "image": facts["shape"],
                "target_mask": facts["shape"],
            },
            "output_dtype_by_role": {
                "image": facts["image_dtype"],
                "target_mask": facts["label_dtype"],
            },
            "output_labels_by_role": {"target_mask": output_label_table(facts["labels"])},
            "affine": [[float(value) for value in row] for row in affine],
            "spacing_mm": [float(value) for value in spacing_mm],
            "decode": {
                "roi": [int(value) for value in roi],
                "overlap": float(overlap),
                "autoencoder_tp_num_splits": int(vae_ctor["num_splits"]),
                "seam_audit": result.seam_audit,
            },
            "timings_s": {
                "cold_weight_load": load_s,
                "diffusion_weight_load": diffusion_load_s,
                "vae_weight_load": vae_load_s,
                **dict(result.stage_timings_s),
                "host_export": export_s,
                "total_stage": elapsed_s,
            },
            "peak_memory_bytes": peak_memory_bytes,
            "mlx_default_device": default_device,
            "mlx_host": cast(JsonObject, host.to_payload()),
            "runtime_optimizations": {
                "dtype": "float16" if active_precision() == "fast-fp16" else "float32",
                # Fast arithmetic runs every UNet and ControlNet self-attention through the
                # flash kernel, which the supported grids always fit (32-wide heads,
                # token counts divisible by 32). Source arithmetic does not use it.
                "flash_attention": active_precision() != "source-fp32",
                "cfg_execution": "disabled",
            },
            "implementation": "NVIDIA-Medtech/NV-Generate-CTMR",
            "variant": "rflow-ct",
            "source_ref": PINNED_NV_GENERATE_REVISION,
            "framework_source_ref": PINNED_MONAI_REVISION,
            # Upstream checkpoint pins; run() records the folder's own revision.
            "source": source_pins("ct"),
            "weights_path": weights_dir.as_posix(),
            "requires_human_review": True,
            "warning": WARNING,
        },
    }


def _run_paired(
    *,
    output: Path,
    weights_dir: Path,
    mask_weights_dir: Path,
    label_dict_path: Path,
    size_database_path: Path,
    options: _Options,
) -> RunResult[str]:
    """Generate a mask with the learned model, then run the from-mask CT stage on it."""

    started_at = datetime.now(UTC)
    started = time.perf_counter()
    mask_output = output.joinpath(*_MASK_STAGE_DIR)
    lineage = derive_seed_lineage(options.seed)
    mask_stage = _run_paired_mask_stage(
        output=mask_output,
        mask_weights_dir=mask_weights_dir,
        label_dict_path=label_dict_path,
        size_database_path=size_database_path,
        options=options,
        seed=lineage.mask,
    )
    ct_options = _from_mask_stage_options(options, lineage.ct)
    conditioning_mask = mask_stage["outputs"]["conditioning_mask"]
    ct_stage = _run_from_mask(
        output=output,
        weights_dir=weights_dir,
        mask_path=conditioning_mask,
        options=ct_options,
        seed=lineage.ct,
        output_anatomy=options.anatomy,
        mask_from_model=True,
    )
    outputs = {
        **ct_stage["outputs"],
        "conditioning_mask_qc": ct_stage["outputs"]["mask_qc"],
        "generated_mask": mask_stage["outputs"]["generated_mask"],
        "conditioning_mask": conditioning_mask,
        "mask_qc": mask_stage["outputs"]["mask_qc"],
    }
    artifacts = {
        **ct_stage["artifacts"],
        "conditioning_mask_qc": _report_artifact(),
        "generated_mask": mask_stage["artifacts"]["generated_mask"],
        "conditioning_mask": mask_stage["artifacts"]["conditioning_mask"],
        "mask_qc": mask_stage["artifacts"]["mask_qc"],
    }
    details: JsonObject = dict(ct_stage["details"])
    for role, labels in (
        ("generated_mask", mask_stage["details"]["labels"]),
        ("conditioning_mask", mask_stage["details"]["conditioning_labels"]),
    ):
        _set_paired_role_metadata(
            details,
            role,
            shape=cast(list[int], mask_stage["details"]["shape"]),
            labels=cast(list[int], labels),
        )
    details.update(
        {
            "generation_mode": "paired",
            "input": {
                "anatomy": list(options.anatomy),
                "anatomy_size": [
                    {"anatomy": item.anatomy, "scale": item.scale} for item in options.anatomy_size
                ],
            },
            "mask_generation": {
                **mask_stage["details"],
                "random_seed": lineage.mask,
            },
            "seed_lineage": lineage.to_payload(),
            "options": options_payload(options),
            "started_at": started_at.isoformat(timespec="seconds"),
            "elapsed_s": round(time.perf_counter() - started, 4),
        }
    )
    return {"outputs": _posix(outputs), "artifacts": artifacts, "details": details}


def _run_paired_mask_stage(
    *,
    output: Path,
    mask_weights_dir: Path,
    label_dict_path: Path,
    size_database_path: Path,
    options: _Options,
    seed: int,
) -> RunResult[Path]:
    """Sample a mask with the learned model, post-process it, run structural QC and write it.

    Writes the generated mask (requested anatomy kept, other anatomy folded into
    body 200), the conditioning mask (full post-processed map) and the QC receipt.
    A mask that fails structural QC raises ``ModelExecutionError`` after both masks
    and the receipt are written.
    """

    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    mask_path = output / _GENERATED_MASK
    conditioning_path = output / _CONDITIONING_MASK
    qc_path = output / _MASK_QC
    try:
        controls = prepare_mask_generation_controls(
            anatomy=options.anatomy,
            body_regions=(),
            anatomy_sizes=options.anatomy_size,
            anatomy_size_database_path=size_database_path,
        )
        if controls.anatomy_size is None:
            raise InvalidInputError("paired Path A did not produce an anatomy-size condition")
        resolved_anatomy_size = dict(
            zip(MASK_ANATOMY_SIZE_SLOTS, controls.anatomy_size.tolist(), strict=True)
        )
        mx = import_mlx()
        label_id_map = load_mask_label_id_map(label_dict_path)
        from mlx_generate_ctmr.fast_fp32 import drop_packed_weights

        vae_weights: dict[str, Array] = {}
        with bounded_stage_cache_limit(mx):
            mx.reset_peak_memory()
            try:
                latent, scale_factor = _sample_owned_mask_latent(
                    mask_weights_dir, mx, controls.anatomy_size, options=options, seed=seed,
                )
                mx.clear_cache()
                vae_weights, _ = _load_mask_network(mask_weights_dir, "vae", mx)
                mx.eval(*vae_weights.values())
                labels = sliding_window_decode_mask_labels_ncdhw(
                    latent, vae_weights, label_id_map=label_id_map, scale_factor=scale_factor,
                    constructor=PRODUCTION_MASK_VAE_CONSTRUCTOR, mx=mx,
                    roi=options.sliding_window_size or DEFAULT_ROI_SIZE,
                    overlap=(DEFAULT_OVERLAP if options.sliding_window_overlap is None
                             else options.sliding_window_overlap),
                )
                del latent
            finally:
                drop_packed_weights(vae_weights.values())
        raw_labels = np.asarray(labels[0, 0], dtype=np.int16)
        processed_labels = postprocess_mask(
            raw_labels, target_tumor_label=controls.target_tumor_label
        )
        affine = np.diag((*MASK_SPACING_MM, 1.0)).astype(np.float64)
        if options.geometry is not None:
            processed_labels, affine = resample_mask_geometry(
                processed_labels, affine, target=options.geometry
            )
        processed_mlx = mx.array(
            processed_labels[None, None], dtype=mx.int32
        )
        selected = select_canonical_mask_labels_ncdhw(
            processed_mlx,
            anatomy=options.anatomy,
            mx=mx,
        )
        host_labels = np.asarray(selected[0, 0], dtype=np.int16)
        target_shape = _MASK_SHAPE if options.geometry is None else options.geometry.shape
        target_spacing = MASK_SPACING_MM if options.geometry is None else options.geometry.spacing
        if host_labels.shape != target_shape:
            raise InvalidInputError(
                f"paired mask shape {host_labels.shape} != target {target_shape}"
            )
        publish({
            conditioning_path: lambda staged: write_volume(
                staged, processed_labels, affine, dtype=np.int16
            ),
            mask_path: lambda staged: write_volume(staged, host_labels, affine, dtype=np.int16),
        })
        receipt = validate_write_and_require_maisi_mask(
            qc_path,
            host_labels,
            spacing=target_spacing,
            orientation=MASK_ORIENTATION,
            anatomy=options.anatomy,
        )
        peak = mx.get_peak_memory()
    except (AssetNotReadyError, MissingDependencyError):
        raise
    except _RUNTIME_ERRORS as error:
        raise ModelExecutionError(f"MAISI paired-mask MLX failed: {error}") from error
    host_unique = np.unique(host_labels).tolist()
    conditioning_unique = np.unique(processed_labels).tolist()
    return {
        "outputs": {
            "generated_mask": mask_path,
            "conditioning_mask": conditioning_path,
            "mask_qc": qc_path,
        },
        "artifacts": {
            "generated_mask": _label_map_artifact(host_unique),
            "conditioning_mask": _label_map_artifact(conditioning_unique),
            "mask_qc": _report_artifact(),
        },
        "details": {
            "shape": list(target_shape),
            "spacing_mm": list(target_spacing),
            "orientation": list(MASK_ORIENTATION),
            "labels": host_unique,
            "conditioning_labels": conditioning_unique,
            "resolved_anatomy_size": resolved_anatomy_size,
            "num_inference_steps": options.mask_generation_num_inference_steps or 1000,
            "mask_qc": cast(JsonObject, receipt.to_payload()),
            "elapsed_s": round(time.perf_counter() - started, 4),
            "peak_memory_bytes": peak,
            "mask_weights_path": mask_weights_dir.as_posix(),
        },
    }


def parse_options(
    *,
    generation_mode: str,
    anatomy: Sequence[str],
    anatomy_size: Mapping[str, float] | None,
    seed: int,
    num_inference_steps: int | None,
    mask_generation_num_inference_steps: int | None,
    sliding_window_size: Sequence[int] | None,
    sliding_window_overlap: float | None,
    autoencoder_tp_num_splits: int | None,
) -> _Options:
    """Validate the CT-mode options and return them normalized.

    Anatomy names are resolved to canonical MAISI names; ``anatomy_size`` maps names
    to scales (see ``NvGenerateAnatomySize``). Step counts are 1..1000,
    ``autoencoder_tp_num_splits`` is one of 1, 2, 4, 8, 16, ``sliding_window_size``
    is three positive multiples of 16 (latent voxels) and ``sliding_window_overlap``
    is in [0, 1). ``from_mask`` accepts no anatomy controls; ``paired`` requires an
    anatomy selection.

    Raises:
        InvalidInputError: If any option is invalid.
    """

    if not isinstance(cast(object, generation_mode), str) or generation_mode not in {
        "paired",
        "from_mask",
    }:
        raise InvalidInputError(
            "MLX NV-Generate-CT generation_mode must be paired or from_mask; "
            f"got {generation_mode!r}"
        )
    if isinstance(anatomy, str) or not all(
        isinstance(cast(object, value), str) for value in anatomy
    ):
        raise InvalidInputError("NV-Generate-CT anatomy must be a list of names")
    if any(not value.strip() for value in anatomy):
        raise InvalidInputError("NV-Generate-CT anatomy names must not be empty")
    try:
        normalized = tuple(normalize_maisi_anatomy_name(value) for value in anatomy)
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from exc
    if len(set(normalized)) != len(normalized):
        raise InvalidInputError("NV-Generate-CT anatomy names must be unique")
    sizes = _parse_anatomy_sizes(anatomy_size)
    if len({item.anatomy for item in sizes}) != len(sizes):
        raise InvalidInputError("NV-Generate-CT controllable anatomy names must be unique")
    controlled = tuple(item.anatomy for item in sizes)
    if len(NV_GENERATE_CT_SIZE_CONTROL_PATHOLOGIES.intersection(controlled)) > 1:
        raise InvalidInputError(
            "NV-Generate-CT size control supports at most one pathology per run"
        )
    if controlled and not set(controlled).issubset(normalized):
        raise InvalidInputError("NV-Generate-CT anatomy must include every anatomy-size target")
    if isinstance(cast(object, seed), bool) or not isinstance(cast(object, seed), int) or seed < 0:
        raise InvalidInputError("NV-Generate-CT seed must be a non-negative integer")
    for field, value in (
        ("num_inference_steps", num_inference_steps),
        ("mask_generation_num_inference_steps", mask_generation_num_inference_steps),
        ("autoencoder_tp_num_splits", autoencoder_tp_num_splits),
    ):
        if value is not None and (
            isinstance(cast(object, value), bool) or not isinstance(cast(object, value), int)
        ):
            raise InvalidInputError(f"NV-Generate-CT {field} must be an integer")
        if value is not None and value <= 0:
            raise InvalidInputError(f"NV-Generate-CT {field} must be positive")
    if num_inference_steps is not None and num_inference_steps > 1000:
        raise InvalidInputError("NV-Generate-CT num_inference_steps must be in 1..1000")
    if (
        mask_generation_num_inference_steps is not None
        and mask_generation_num_inference_steps > 1000
    ):
        raise InvalidInputError(
            "NV-Generate-CT mask_generation_num_inference_steps must be in 1..1000"
        )
    if autoencoder_tp_num_splits not in {None, 1, 2, 4, 8, 16}:
        raise InvalidInputError(
            "NV-Generate-CT autoencoder_tp_num_splits must be 1, 2, 4, 8, or 16"
        )
    window: tuple[int, int, int] | None = None
    if sliding_window_size is not None:
        values = tuple(sliding_window_size)
        if len(values) != 3 or any(
            isinstance(cast(object, value), bool) or not isinstance(cast(object, value), int)
            for value in values
        ):
            raise InvalidInputError("NV-Generate-CT sliding_window_size must be three integers")
        if any(value <= 0 or value % 16 for value in values):
            raise InvalidInputError(
                "NV-Generate-CT sliding-window dimensions must be positive multiples of 16"
            )
        window = (values[0], values[1], values[2])
    overlap: float | None = None
    if sliding_window_overlap is not None:
        if isinstance(cast(object, sliding_window_overlap), bool) or not isinstance(
            cast(object, sliding_window_overlap), int | float
        ):
            raise InvalidInputError("NV-Generate-CT sliding_window_overlap must be a number")
        overlap = float(sliding_window_overlap)
        if not 0.0 <= overlap < 1.0:
            raise InvalidInputError(
                "NV-Generate-CT sliding_window_overlap must be at least 0 and less than 1"
            )
    if generation_mode == "from_mask":
        if normalized or sizes:
            raise InvalidInputError(
                "from_mask uses the supplied label geometry and does not accept anatomy controls"
            )
        if mask_generation_num_inference_steps is not None:
            raise InvalidInputError("NV-Generate-CT MLX from_mask does not run mask generation")
    else:
        if not normalized:
            raise InvalidInputError("paired generation requires a nonempty anatomy selection")
    return _Options(
        generation_mode=generation_mode,
        anatomy=normalized,
        anatomy_size=sizes,
        seed=seed,
        num_inference_steps=num_inference_steps,
        mask_generation_num_inference_steps=mask_generation_num_inference_steps,
        sliding_window_size=window,
        sliding_window_overlap=overlap,
        autoencoder_tp_num_splits=autoencoder_tp_num_splits,
    )


def _parse_anatomy_sizes(
    anatomy_size: Mapping[str, float] | None,
) -> tuple[NvGenerateAnatomySize, ...]:
    """Convert the `{anatomy name: size scale}` mapping to validated entries; raises
    InvalidInputError for non-mappings, non-string names or non-numeric scales.
    """
    if anatomy_size is None:
        return ()
    if not isinstance(cast(object, anatomy_size), Mapping):
        raise InvalidInputError(
            'NV-Generate-CT anatomy_size must map names to scales, e.g. {"hepatic tumor": 0.3}'
        )
    sizes: list[NvGenerateAnatomySize] = []
    for name, scale in anatomy_size.items():
        if not isinstance(cast(object, name), str):
            raise InvalidInputError("NV-Generate-CT anatomy_size names must be strings")
        if isinstance(scale, bool) or not isinstance(cast(object, scale), int | float):
            raise InvalidInputError(f"NV-Generate-CT anatomy_size[{name!r}] must be a number")
        try:
            sizes.append(NvGenerateAnatomySize(name, float(scale)))
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc
    return tuple(sizes)


def options_payload(options: _Options) -> JsonObject:
    """Return the effective options (defaults filled in) as a JSON-serializable record."""

    return {
        "generation_mode": options.generation_mode,
        "num_output_samples": 1,
        "anatomy": list(options.anatomy),
        "body_regions": list(options.body_regions),
        "output_size": None if options.geometry is None else list(options.geometry.shape),
        "spacing_mm": None if options.geometry is None else list(options.geometry.spacing),
        "controllable_anatomy_size": [[item.anatomy, item.scale] for item in options.anatomy_size],
        "random_seed": options.seed,
        "num_inference_steps": options.num_inference_steps or 30,
        "mask_generation_num_inference_steps": (
            None
            if options.generation_mode == "from_mask"
            else options.mask_generation_num_inference_steps or 1000
        ),
        "sliding_window_size": list(options.sliding_window_size or DEFAULT_ROI_SIZE),
        "sliding_window_overlap": (
            DEFAULT_OVERLAP
            if options.sliding_window_overlap is None
            else options.sliding_window_overlap
        ),
        "cfg_guidance_scale": 0.0,
        "autoencoder_tp_num_splits": options.autoencoder_tp_num_splits
        or int(PRODUCTION_VAE_CONSTRUCTOR["num_splits"]),
        "runtime": "mlx",
    }


def derive_seed_lineage(root_seed: int) -> SeedLineage:
    """Derive stable, distinct non-negative 31-bit child seeds from ``root_seed``.

    Each child is the first four bytes of a SHA-256 over a fixed salt, the root seed
    and the stage name (``mask``, ``ct``, ``pet``), masked to 31 bits.

    Raises:
        InvalidInputError: If ``root_seed`` is not a non-negative integer.
    """

    if isinstance(root_seed, bool) or not isinstance(cast(object, root_seed), int) or root_seed < 0:
        raise InvalidInputError("pipeline root seed must be a non-negative integer")
    children = tuple(_child_seed(root_seed, stage) for stage in ("mask", "ct", "pet"))
    if len(set(children)) != len(children):
        raise RuntimeError("pipeline child-seed derivation produced a collision")
    mask, ct, pet = children
    return SeedLineage(root=root_seed, mask=mask, ct=ct, pet=pet)


def _child_seed(root_seed: int, stage: str) -> int:
    # Fixed salt: a seed deterministically reproduces the same child seeds. The salt
    # keeps the package's pre-rename name so existing seeds still map to the same
    # children; changing it would change every paired run.
    """Derive a deterministic stage-specific seed from a root seed."""
    digest = hashlib.sha256(f"mlx_generate.maisi_pet.v1:{root_seed}:{stage}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFF_FFFF


def prepare_maisi_mask(source: Path, destination: Path) -> MaskFacts:
    """Validate decoded MAISI labels and save their canonical RAS copy in millimeters.

    Normalize spatial units, including affine translations and coded forms, without
    resampling. Unspecified spatial units retain the established mm interpretation.
    The copy at ``destination`` has its axes permuted or flipped to RAS and an
    integer dtype (exactly integer-valued floating-point labels become uint8).
    Validate the decoded labels before narrowing their dtype.
    Returns the canonical ``shape``, header ``spacing`` (mm) and the sorted unique
    ``labels``.

    Raises:
        InvalidInputError: If the file is unreadable or not 3D, the grid or spacing
            is outside the MAISI mask contract, or the labels are non-integral,
            outside 0..132 plus 200, or lack body label 200.
    """

    data, affine, facts = _read_maisi_mask(source)
    publish({destination: lambda staged: write_volume(staged, data, affine, dtype=data.dtype.type)})
    return facts


def _read_maisi_mask(source: Path) -> tuple[HostArray, Float64Array, MaskFacts]:
    """Validate a MAISI mask as ``prepare_maisi_mask`` does and return its canonical arrays.

    Nothing is written, so a caller can apply further checks before saving.
    """
    volume = read_volume(source, role="MAISI mask", dtype=None)
    ornt = orientation_transform(volume.affine, "RAS")
    oriented_data, canonical_affine = orient(volume.data[None], volume.affine, "RAS")
    data = oriented_data[0]
    perm = np.argsort(ornt[:, 0])
    shape = (int(data.shape[0]), int(data.shape[1]), int(data.shape[2]))
    spacing = (
        float(volume.zooms[int(perm[0])]),
        float(volume.zooms[int(perm[1])]),
        float(volume.zooms[int(perm[2])]),
    )
    try:
        validate_maisi_geometry(shape, spacing)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    # NIfTI scaling can decode integer storage into fractional floating labels.
    floating_labels = np.issubdtype(data.dtype, np.floating)
    if floating_labels:
        if not np.all(np.isfinite(data)):
            raise InvalidInputError("MAISI mask contains non-finite label values")
        rounded = np.rint(data)
        if not np.array_equal(data, rounded):
            raise InvalidInputError(
                "MAISI mask floating-point voxels must be exactly integer-valued"
            )
    elif not np.issubdtype(data.dtype, np.integer):
        raise InvalidInputError(
            f"MAISI mask must contain categorical integer labels; got {data.dtype}"
        )
    labels = tuple(int(value) for value in np.unique(data))
    unknown = tuple(value for value in labels if value not in _VALID_LABELS)
    if unknown:
        raise InvalidInputError(
            "MAISI mask contains labels outside 0..132 plus body label 200: "
            + ", ".join(str(value) for value in unknown[:10])
        )
    if 200 not in labels:
        raise InvalidInputError(
            "MAISI mask is missing body-envelope label 200; add it before generation"
        )
    if floating_labels:
        data = data.astype(np.uint8)
    return data, canonical_affine, {
        "shape": list(shape),
        "spacing": list(spacing),
        "labels": list(labels),
    }


def _validate_output_arrays(
    image_data: HostArray,
    image_affine: Float64Array,
    label_data: HostArray,
    label_affine: Float64Array,
    *,
    image_dtype: str | None = None,
    expected_label_dtype: str | None = None,
) -> PairFacts:
    """Validate synthetic CT/label arrays in memory without rewriting output files."""
    image_facts = _validate_image_arrays(image_data, image_dtype=image_dtype)
    if not same_grid(
        image_data.shape, image_affine, label_data.shape, label_affine, atol_mm=1e-4
    ):
        raise RuntimeError("NV-Generate-CT and label must share shape and NIfTI affine")
    if not np.issubdtype(label_data.dtype, np.integer):
        if not np.issubdtype(label_data.dtype, np.floating):
            raise RuntimeError(f"MAISI label output must be numeric; got {label_data.dtype}")
        if not np.isfinite(label_data).all():
            raise RuntimeError("MAISI label output contains NaN or infinite voxels")
        rounded = np.rint(label_data)
        if not np.array_equal(label_data, rounded):
            raise RuntimeError("MAISI label output contains non-integral label values")
    labels = {int(value) for value in np.unique(label_data)}
    if not labels.issubset(_VALID_LABELS):
        raise RuntimeError("MAISI label output contains values outside its 132-class vocabulary")
    if not any(value != 0 for value in labels):
        raise RuntimeError("MAISI label output contains no labeled voxels")
    return {
        "shape": image_facts["shape"],
        "image_dtype": image_facts["dtype"],
        "label_dtype": expected_label_dtype or str(label_data.dtype),
        "labels": sorted(labels),
    }


def validate_output_pair(image_path: Path, label_path: Path) -> PairFacts:
    """Validate an exported CT/label NIfTI pair without mutating files on disk."""
    image_affine, image_shape, image_facts = _load_validated_image(image_path)
    try:
        label = read_volume(label_path, role="MAISI label output", dtype=None)
    except InvalidInputError as exc:
        raise RuntimeError(str(exc)) from exc
    if not same_grid(image_shape, image_affine, label.data.shape, label.affine, atol_mm=1e-4):
        raise RuntimeError("NV-Generate-CT and label must share shape and NIfTI affine")
    return _validate_output_arrays(
        np.empty(image_shape, dtype=np.float32),
        image_affine,
        label.data,
        label.affine,
        image_dtype=image_facts["dtype"],
    )


def output_label_table(values: Sequence[int]) -> list[dict[str, int | str]]:
    """Name every nonzero MAISI label value."""

    return [{"name": maisi_label(value).name, "value": value} for value in values if value != 0]


def _label_map_artifact(values: Sequence[int]) -> Artifact:
    """Describe an int16 MAISI label NIfTI that holds the label ``values``.

    The grid is generated or reoriented from the mask input, so no input argument
    names its grid. Background 0 is not a named label.
    """
    return artifact(
        kind="label_map",
        coordinate_space="image_physical",
        labels=cast("list[OutputLabel]", output_label_table(values)),
    )


def _report_artifact() -> Artifact:
    """Describe a JSON QC receipt."""
    return artifact(kind="report", coordinate_space="not_applicable")


def _validate_image_arrays(
    image_data: HostArray, *, image_dtype: str | None = None
) -> ImageFacts:
    """Validate synthetic CT voxel range and finiteness."""
    numeric_image = cast(NumericArray, image_data)
    if not np.isfinite(image_data).all():
        raise RuntimeError("NV-Generate CT contains NaN or infinite voxels")
    if image_data.size == 0 or float(numeric_image.min()) == float(numeric_image.max()):
        raise RuntimeError("NV-Generate CT is empty or constant-valued")
    if int(np.count_nonzero(numeric_image > -1000.0)) == 0:
        raise RuntimeError("NV-Generate-CT contains no non-air voxels")
    return {
        "shape": [int(image_data.shape[0]), int(image_data.shape[1]), int(image_data.shape[2])],
        "dtype": image_dtype or str(image_data.dtype),
    }


def _load_validated_image(
    image_path: Path,
) -> tuple[Float64Array, tuple[int, ...], ImageFacts]:
    """Load the output NIfTI and reject non-finite, empty/constant, or all-air (every voxel <= -1000
    HU) data with RuntimeError.
    """
    try:
        image = read_volume(image_path, role="NV-Generate CT", dtype=None)
    except InvalidInputError as exc:
        raise RuntimeError(str(exc)) from exc
    return image.affine, image.data.shape, _validate_image_arrays(image.data)


def _load_ct_network(
    weights_dir: Path, mx: MlxRuntime, network: str
) -> tuple[dict[str, Array], float | None]:
    """Admit one CT network; return its optional UNet latent scale."""
    try:
        return load_network(
            network_file(weights_dir),
            network=network,
            mx=mx,
            catalog=load_catalog(),
        )
    except InvalidInputError as exc:
        raise AssetNotReadyError(
            f"NV-Generate-CT from-mask weights in {weights_dir} do not match the catalog: {exc}",
            reason=str(exc), hint=_CT_WEIGHTS_HINT,
        ) from exc


def _sample_owned_ct_latent(
    weights_dir: Path,
    mx: MlxRuntime,
    label: HostArray,
    spacing_mm: Sequence[float],
    *,
    affine: HostArray,
    seed: int,
    options: _Options,
) -> tuple[FromMaskLatent, float]:
    """Release caller-owned diffusion dictionaries before the runner loads its VAE."""
    started = time.perf_counter()
    unet, factor = _load_ct_network(weights_dir, mx, "unet")
    controlnet, _ = _load_ct_network(weights_dir, mx, "controlnet")
    if factor is None:
        raise AssetNotReadyError(
            "converted UNet is missing scale_factor",
            reason=f"missing scale_factor in {weights_dir / 'model.safetensors'}",
            hint=_CT_WEIGHTS_HINT,
        )
    mx.eval(*unet.values(), *controlnet.values())
    loaded = time.perf_counter() - started
    sampled = sample_ct_latent_ncdhw(
        label, spacing_mm, unet_weights=unet, controlnet_weights=controlnet,
        unet_constructor=PRODUCTION_UNET_CONSTRUCTOR,
        controlnet_constructor=PRODUCTION_CONTROLNET_CONSTRUCTOR,
        mx=mx, scale_factor=factor, seed=seed,
        num_inference_steps=options.num_inference_steps or 30, affine=affine,
    )
    return sampled, loaded


def _sample_owned_mask_latent(
    weights_dir: Path, mx: MlxRuntime, anatomy_size: HostArray, *, options: _Options, seed: int
) -> tuple[Array, float]:
    """Own mask diffusion weights through evaluated sampling, then release their packing."""
    from mlx_generate_ctmr.fast_fp32 import drop_packed_weights, prepare_unet_weights

    unet, factor = _load_mask_network(weights_dir, "unet", mx)
    if factor is None:
        raise AssetNotReadyError(
            "converted paired-mask UNet is missing scale_factor",
            reason=f"missing scale_factor in {weights_dir / 'model.safetensors'}",
            hint=_MASK_WEIGHTS_HINT,
        )
    mx.eval(*unet.values())
    try:
        mode = active_precision()
        if mode != "source-fp32":
            prepare_unet_weights(unet, mx, half=mode == "fast-fp16")
        latent = sample_mask_latent_ncdhw(
            anatomy_size=anatomy_size, unet_weights=unet, constructor=_MASK_UNET_CONSTRUCTOR,
            mx=mx, num_inference_steps=options.mask_generation_num_inference_steps or 1000,
            latent_shape=_MASK_LATENT_SHAPE, seed=seed,
        )
        mx.eval(latent)
        return latent, factor
    finally:
        # Release before decoding, even when a traceback still holds the UNet.
        drop_packed_weights(unet.values())


def _load_mask_network(
    weights_dir: Path, network: str, mx: MlxRuntime
) -> tuple[dict[str, Array], float | None]:
    """Load one paired-mask network's weights (and its scale factor, if stored); raises
    AssetNotReadyError on a catalog mismatch.
    """
    try:
        return load_mask_network(
            network_file(weights_dir),
            network=network,
            mx=mx,
            catalog=load_mask_catalog(),
        )
    except InvalidInputError as exc:
        raise AssetNotReadyError(
            f"NV-Generate-CT mask-generation weights in {weights_dir} do not match the "
            f"catalog: {exc}",
            reason=str(exc),
            hint=_MASK_WEIGHTS_HINT,
        ) from exc


def require_weights_dir(
    path: _PathArg,
    *,
    networks: Sequence[str],
    catalog: Catalog,
    label: str,
    hint: str,
) -> Path:
    """Return the supplied weights folder after expanding '~' and checking its native file.

    Uses ``model.safetensors``, selecting each network's tensors by its
    ``<network>.`` prefix. Each selected
    network must hold exactly the catalog's tensor names (plus ``scale_factor``
    for the UNet); contents and conversion receipts are not otherwise validated here.

    Raises:
        AssetNotReadyError: If the directory or a file is missing, unreadable, or its
            tensor names differ from the catalog.
    """

    from safetensors import SafetensorError, safe_open

    directory = Path(path).expanduser()
    if not directory.is_dir():
        raise AssetNotReadyError(
            f"{label} directory is missing: {directory}",
            reason=f"missing {directory.as_posix()}",
            hint=hint,
        )
    specs = catalog["networks"]
    file = network_file(directory)
    if not file.is_file():
        raise AssetNotReadyError(
            f"{label} are missing {file}",
            reason=f"missing {file.as_posix()}",
            hint=hint,
        )
    try:
        with safe_open(file, framework="np") as tensors:
            names = set(tensors.keys())
    except (OSError, ValueError, SafetensorError) as exc:
        raise AssetNotReadyError(
            f"{label} file {file} is not a readable tensor archive: {exc}",
            reason=f"unreadable {file.as_posix()}",
            hint=hint,
        ) from exc
    for network in networks:
        prefix = network + "."
        present = {key.removeprefix(prefix) for key in names if key.startswith(prefix)}
        expected = {str(item["name"]) for item in specs[network]["tensors"]}
        if network == "unet":
            expected.add("scale_factor")
        missing = sorted(expected - present)
        unexpected = sorted(present - expected)
        if missing or unexpected:
            problem = (
                f"is missing {missing[0]}" if missing else f"has unexpected tensor {unexpected[0]}"
            )
            raise AssetNotReadyError(
                f"{label} file {file} {problem} ({len(missing)} missing, "
                f"{len(unexpected)} unexpected)",
                reason=f"mismatched {file.as_posix()}",
                hint=hint,
            )
    return directory


def _with_mask_geometry(
    options: _Options,
    body_regions: Sequence[str],
    output_size: Sequence[int] | None,
    spacing_mm: Sequence[float] | None,
) -> _Options:
    """Validate mask-generation geometry and attach it to the options.

    `output_size` (voxels) and `spacing_mm` default to the production mask geometry. `from_mask`
    runs take geometry from the mask and reject `body_regions`, `output_size` and `spacing_mm`. The
    CT field of view in X must be at least 256 mm. Raises InvalidInputError for invalid or
    conflicting values.
    """
    from dataclasses import replace

    from mlx_generate_ctmr.mask_condition import normalize_body_region_indices

    if options.generation_mode == "from_mask":
        if body_regions or output_size is not None or spacing_mm is not None:
            raise InvalidInputError(
                "from_mask takes its geometry from the mask and does not accept body_regions"
            )
        return options
    if options.anatomy_size and body_regions:
        raise InvalidInputError("body_regions cannot be combined with anatomy_size controls")
    try:
        normalize_body_region_indices(body_regions)
        shape = tuple(output_size) if output_size is not None else _MASK_SHAPE
        spacing = tuple(spacing_mm) if spacing_mm is not None else MASK_SPACING_MM
        if len(shape) != 3 or len(spacing) != 3:
            raise ValueError("output_size and spacing_mm must have three values")
        if any(isinstance(v, bool) or not isinstance(cast(object, v), int) for v in shape):
            raise ValueError("output_size must contain integers")
        geometry = MaskGeometry(
            (shape[0], shape[1], shape[2]), (spacing[0], spacing[1], spacing[2])
        )
        validate_maisi_geometry(geometry.shape, geometry.spacing)
        if geometry.shape[0] * geometry.spacing[0] < 256 or (
            geometry.shape[1] * geometry.spacing[1] < 256
        ):
            raise ValueError("CT output field of view in X/Y must be at least 256 mm")
        require_supported_production_shape(geometry.shape)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    return replace(options, body_regions=tuple(body_regions), geometry=geometry)


def _from_mask_stage_options(options: _Options, seed: int) -> _Options:
    """Build single-stage CT options reusing decoding and step settings."""
    return _Options(
        generation_mode="from_mask",
        anatomy=(),
        anatomy_size=(),
        seed=seed,
        num_inference_steps=options.num_inference_steps,
        mask_generation_num_inference_steps=None,
        sliding_window_size=options.sliding_window_size,
        sliding_window_overlap=options.sliding_window_overlap,
        autoencoder_tp_num_splits=options.autoencoder_tp_num_splits,
    )


def _set_paired_role_metadata(
    details: JsonObject, role: str, *, shape: list[int], labels: list[int]
) -> None:
    """Record label-map role metadata into a paired CT details dictionary."""
    cast(dict[str, str], details["output_kind_by_role"])[role] = "label_map"
    cast(dict[str, list[int]], details["output_shape_by_role"])[role] = shape
    cast(dict[str, str], details["output_dtype_by_role"])[role] = "int16"
    cast(dict[str, list[dict[str, int | str]]], details["output_labels_by_role"])[role] = (
        output_label_table(labels)
    )


def _write_geometry_mask(path: Path, labels: HostArray, affine: Float64Array) -> None:
    """Write categorical mask values atomically with the supplied affine."""
    publish({path: lambda staged: write_volume(staged, labels, affine, dtype=np.int16)})


def _run_archive_paired(
    output: Path,
    weights_dir: Path,
    database: Path,
    directory: Path,
    options: _Options,
) -> RunResult[str]:
    """Select and resample an archive mask, then execute the same learned MLX CT action."""
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    geometry = options.geometry or MaskGeometry(_MASK_SHAPE, MASK_SPACING_MM)
    lineage = derive_seed_lineage(options.seed)
    try:
        candidates = load_mask_archive(database, directory)
        candidate, labels, affine = select_archive_mask(
            candidates,
            anatomy=options.anatomy,
            body_regions=options.body_regions,
            target=geometry,
            seed=lineage.mask,
        )
    except (OSError, ValueError) as error:
        raise InvalidInputError(f"MAISI archive mask selection failed: {error}") from error
    labels = augment_archive_mask(labels, seed=lineage.mask)
    stage = output.joinpath(*_MASK_STAGE_DIR)
    conditioning = stage / _CONDITIONING_MASK
    _write_geometry_mask(conditioning, labels, affine)
    qc = stage / _MASK_QC
    receipt = validate_write_and_require_maisi_mask(
        qc,
        labels,
        spacing=geometry.spacing,
        orientation=MASK_ORIENTATION,
        anatomy=options.anatomy,
    )
    ct_options = _from_mask_stage_options(options, lineage.ct)
    ct = _run_from_mask(
        output=output,
        weights_dir=weights_dir,
        mask_path=conditioning,
        options=ct_options,
        seed=lineage.ct,
        output_anatomy=options.anatomy,
        mask_from_model=True,
    )
    unique_labels = np.unique(labels).tolist()
    details: JsonObject = dict(ct["details"])
    _set_paired_role_metadata(
        details,
        "conditioning_mask",
        shape=[int(dim) for dim in labels.shape],
        labels=unique_labels,
    )
    details.update(
        {
            "generation_mode": "paired",
            "seed_lineage": lineage.to_payload(),
            "options": options_payload(options),
            "mask_generation": {
                "path": "archive",
                "augmentation": "source_body_zoom_or_tumor_geometry",
                "augmentation_seed": lineage.mask,
                "augmentation_max_attempts": 1000,
                "source_mask": candidate.path.as_posix(),
                "database": database.as_posix(),
                "mask_qc": cast(JsonObject, receipt.to_payload()),
            },
            "started_at": started_at.isoformat(timespec="seconds"),
            "elapsed_s": round(time.perf_counter() - started, 4),
        }
    )
    outputs = {
        **ct["outputs"],
        "conditioning_mask_qc": ct["outputs"]["mask_qc"],
        "conditioning_mask": conditioning,
        "mask_qc": ct["outputs"]["mask_qc"],
    }
    artifacts = {
        **ct["artifacts"],
        "conditioning_mask_qc": _report_artifact(),
        "conditioning_mask": _label_map_artifact(unique_labels),
        "mask_qc": _report_artifact(),
    }
    return {"outputs": _posix(outputs), "artifacts": artifacts, "details": details}


def _require_asset_file(path: _PathArg, *, label: str) -> Path:
    """Resolve and validate a required asset file path."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise AssetNotReadyError(
            f"Missing {label}: {resolved}",
            reason=f"missing {resolved.as_posix()}",
            hint="Download it from the pinned NV-Generate-CTMR source or nvidia/NV-Generate-CT.",
        )
    return resolved


def _required_argument(value: _PathArg | None, name: str, mode: str) -> _PathArg:
    """Require a named option for the selected generation mode."""
    if value is None:
        raise InvalidInputError(f"{mode} generation requires {name}")
    return value


def _from_mask_outputs(output: Path) -> dict[str, Path]:
    """Return expected output paths for CT generation from a mask."""
    return {
        "image": output / _SYNTHETIC_CT,
        "target_mask": output / _SYNTHETIC_LABEL,
        "prepared_mask": output / _PREPARED_MASK,
        "mask_qc": output / _MASK_QC,
    }


def _paired_outputs(output: Path) -> dict[str, Path]:
    """Return expected output paths for paired mask and CT generation."""
    stage = output.joinpath(*_MASK_STAGE_DIR)
    return {
        **_from_mask_outputs(output),
        "generated_mask": stage / _GENERATED_MASK,
        "conditioning_mask": stage / _CONDITIONING_MASK,
        "stage_mask_qc": stage / _MASK_QC,
    }


def refuse_existing(output: Path, outputs: Mapping[str, Path], *, overwrite: bool) -> None:
    """Raise ``InvalidInputError`` if any planned output exists and ``overwrite`` is false."""
    if overwrite:
        return
    existing = [path for path in outputs.values() if path.exists()]
    if existing:
        raise InvalidInputError(
            f"{existing[0]} already exists in {output}; pass overwrite=true to replace outputs"
        )


def _posix(outputs: Mapping[str, Path]) -> dict[str, str]:
    """Convert output paths to absolute POSIX path strings."""
    return {role: Path(path).resolve().as_posix() for role, path in outputs.items()}


__all__ = [
    "CT_MODEL",
    "MR_BRAIN_MODEL",
    "MR_MODEL",
    "SeedLineage",
    "derive_seed_lineage",
    "options_payload",
    "output_label_table",
    "prepare_maisi_mask",
    "run",
    "validate_output_pair",
]


def _bundle_asset(folder: Path, filename: str, subdirectory: str) -> Path | None:
    """Find a bundled auxiliary file without resolving a cache symlink."""
    for path in (folder / filename, folder / subdirectory / filename):
        if path.is_file():
            return path
    return None
