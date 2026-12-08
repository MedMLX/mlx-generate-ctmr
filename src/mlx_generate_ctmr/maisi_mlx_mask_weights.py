"""MAISI paired mask-generation MLX weight catalog contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import Final

from mlx_generate_ctmr._records import Catalog
from mlx_generate_ctmr.maisi_mlx_common import DESTINATION_DTYPE as DESTINATION_DTYPE
from mlx_generate_ctmr.maisi_mlx_common import IDENTITY_WEIGHT_LAYOUTS as IDENTITY_WEIGHT_LAYOUTS
from mlx_generate_ctmr.maisi_mlx_common import LAYOUT_CONV3D_W as LAYOUT_CONV3D_W
from mlx_generate_ctmr.maisi_mlx_common import LAYOUT_EMBED_W as LAYOUT_EMBED_W
from mlx_generate_ctmr.maisi_mlx_common import LAYOUT_GN_AFFINE as LAYOUT_GN_AFFINE
from mlx_generate_ctmr.maisi_mlx_common import LAYOUT_LINEAR_W as LAYOUT_LINEAR_W
from mlx_generate_ctmr.maisi_mlx_common import LAYOUT_VECTOR as LAYOUT_VECTOR
from mlx_generate_ctmr.maisi_mlx_common import PINNED_MONAI_REVISION as PINNED_MONAI_REVISION
from mlx_generate_ctmr.maisi_mlx_common import PINNED_MONAI_VERSION as PINNED_MONAI_VERSION
from mlx_generate_ctmr.maisi_mlx_common import (
    PINNED_NV_GENERATE_REVISION as PINNED_NV_GENERATE_REVISION,
)
from mlx_generate_ctmr.maisi_mlx_common import PINNED_WEIGHTS_REPO as PINNED_WEIGHTS_REPO
from mlx_generate_ctmr.maisi_mlx_common import PINNED_WEIGHTS_REVISION as PINNED_WEIGHTS_REVISION
from mlx_generate_ctmr.maisi_mlx_common import (
    classify_torch_layout as _classify_torch_layout,
)
from mlx_generate_ctmr.maisi_mlx_common import (
    load_catalog_json,
)
from mlx_generate_ctmr.maisi_mlx_common import (
    mlx_shape_for as _mlx_shape_for,
)
from mlx_generate_ctmr.maisi_mlx_common import parameter_count_of as parameter_count_of
from mlx_generate_ctmr.maisi_mlx_common import source_pins as source_pins
from mlx_generate_ctmr.maisi_mlx_common import validate_catalog as _validate_catalog

LAYOUT_CONV_TRANSPOSE3D_W: Final = "maisi.layout.conv_transpose3d_w"

CATALOG_NAME: Final = "maisi_mlx_mask_generation_weight_catalog.json"

NETWORKS: Final[tuple[str, ...]] = ("vae", "unet")

INVENTORY_TENSOR_COUNTS: Final[dict[str, int]] = {
    "vae": 114,
    "unet": 558,
}
INVENTORY_PARAMETER_COUNTS: Final[dict[str, int]] = {
    "vae": 5_256_509,
    "unet": 197_163_012,
}


CONV_TRANSPOSE3D_WEIGHT_NAMES: Final[frozenset[str]] = frozenset(
    {
        "decoder.blocks.3.conv.conv.conv.weight",
        "decoder.blocks.6.conv.conv.conv.weight",
    }
)


def catalog_path() -> Traversable:
    """Return the packaged paired-mask catalog resource path."""

    return files("mlx_generate_ctmr").joinpath("data", CATALOG_NAME)


def load_catalog() -> Catalog:
    """Load and validate the checked-in paired-mask weight catalog."""

    catalog = load_catalog_json(
        catalog_path(),
        error_message="paired-mask MAISI MLX weight catalog must be a JSON object",
    )
    validate_catalog(catalog)
    return catalog


def validate_catalog(
    catalog: Mapping[str, object], *, require_pinned_inventory: bool = True
) -> None:
    """Validate the paired-mask network catalog against its schema."""
    _validate_catalog(
        catalog,
        tensor_counts=INVENTORY_TENSOR_COUNTS,
        parameter_counts=INVENTORY_PARAMETER_COUNTS,
        inference_flag="used_at_mask_generation_infer",
        classify_layout=classify_torch_layout,
        error_prefix="invalid paired-mask MAISI MLX weight catalog: ",
        require_pinned_inventory=require_pinned_inventory,
    )


def classify_torch_layout(name: str, torch_shape: Sequence[int]) -> str:
    """Return the paired-mask inventory layout for one Torch parameter."""

    return _classify_torch_layout(
        name,
        torch_shape,
        conv_transpose_names=CONV_TRANSPOSE3D_WEIGHT_NAMES,
        conv_transpose_layout=LAYOUT_CONV_TRANSPOSE3D_W,
    )


def mlx_shape_for(layout: str, torch_shape: Sequence[int]) -> tuple[int, ...]:
    """Return the destination shape after the named layout remap."""

    return _mlx_shape_for(layout, torch_shape, conv_transpose_layout=LAYOUT_CONV_TRANSPOSE3D_W)
