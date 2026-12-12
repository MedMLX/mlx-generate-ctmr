"""Host morphology matching the pinned MAISI paired-mask cleanup path."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from medmlx_core.postprocess import binary_mask_slices, keep_largest_component
from numpy.typing import NDArray
from scipy import ndimage as _NDIMAGE

from mlx_generate_ctmr._arrays import BoolArray, HostArray, IntArray

_CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)
_GENERAL_SINGLE_COMPONENT_LABELS = (
    1,
    4,
    10,
    12,
    3,
    28,
    29,
    30,
    31,
    32,
    5,
    14,
    13,
    6,
    7,
    8,
    9,
    10,
    *range(33, 60),
)
_TUMOR_HOST = {23: 28, 24: 4, 26: 1, 27: 62, 128: 200}


def postprocess_mask(labels: HostArray, *, target_tumor_label: int | None) -> IntArray:
    """Clean up a generated MAISI label volume, following the pinned source without Torch.

    ``labels`` is a 3D array of MAISI ids (axes ``(X, Y, Z)``). The body support is
    eroded, reduced to its largest 26-connected component and re-dilated; selected
    organ labels undergo largest-component filtering; tumor labels other than the target are
    replaced by their host organ, and the target tumor is closed and refined
    against its host organ.
    ``target_tumor_label`` is ``None`` or one of 23, 24, 26, 27, 128. Returns an
    int16 array of the same shape. Like the pinned source, enclosed background is
    left unfilled; the CT stage conditions on this map unchanged.

    Two source behaviors are deliberately not reproduced: the hepatic-union
    threshold, whose ``>1`` test cannot hold for mutually exclusive labels, and
    restoration outside retained support, which would resurrect rejected components.
    Original hepatic vessel voxels inside retained support are restored as liver
    label 1, and airway voxels inside body support are restored as airway label 132.

    Raises:
        ValueError: If ``target_tumor_label`` is unsupported, ``labels`` is not 3D, or a
            lung tumor has no labeled neighboring tissue.
    """

    if target_tumor_label not in {None, *_TUMOR_HOST}:
        raise ValueError(f"unsupported generated tumor label: {target_tumor_label}")
    data = np.array(labels, dtype=np.int16, order="C", copy=True)
    if data.ndim != 3:
        raise ValueError(f"paired mask postprocess expects 3D labels; got {data.shape}")
    hepatic_vessel = data == 25
    airway = data == 132

    body_support = _dilate(_keep_largest_binary(_erode(data > 0)))
    data *= body_support

    for tumor, host in _TUMOR_HOST.items():
        if tumor == target_tumor_label:
            _close_label(data, tumor)
            _close_label(data, tumor)
        else:
            data[data == tumor] = host

    if target_tumor_label is not None and target_tumor_label not in {26, 128}:
        _remove_fragments(data, (target_tumor_label,), default_value=200)
    target_tumor = None if target_tumor_label is None else data == target_tumor_label
    organs = (
        _GENERAL_SINGLE_COMPONENT_LABELS
        if target_tumor_label != 128
        else _GENERAL_SINGLE_COMPONENT_LABELS[:18]
    )
    removed = np.zeros(data.shape, dtype=bool) if target_tumor_label in {23, 26, 27} else None
    _remove_fragments(data, organs, default_value=200, removed=removed)

    bowel = (data == 19) | (data == 62)
    intestinal = _keep_largest_binary(bowel | (data == 12) | (data == 13))
    intestinal_remove = bowel & ~intestinal
    data[intestinal_remove] = 200
    del bowel, intestinal

    for organ in organs:
        _close_label(data, organ)

    retained_hepatic_mass = body_support
    if removed is not None and target_tumor is not None and target_tumor.any():
        if target_tumor_label == 26:
            target_tumor, retained_hepatic_mass = _refine_hepatic(
                data, target_tumor, removed, intestinal_remove,
            )
        elif target_tumor_label in {23, 27}:
            _refine_other_tumor(data, target_tumor_label, removed)
    # Restoration must not resurrect components rejected by the cleanup above.
    data[hepatic_vessel & retained_hepatic_mass & body_support] = 1
    data[airway & body_support] = 132
    if target_tumor_label is not None and target_tumor is not None:
        data[target_tumor] = target_tumor_label
    return data


def _refine_hepatic(
    data: IntArray,
    target_tumor: BoolArray,
    organ_remove_mask: BoolArray,
    intestinal_remove: BoolArray,
) -> tuple[BoolArray, BoolArray]:
    """Refine the liver, vessel, and hepatic-tumor support in place."""
    for _ in range(2):
        _fill_removed(data, 1, intestinal_remove)
    for _ in range(2):
        _fill_removed(data, 3, organ_remove_mask)
    # The two-step dilation is already a subset of the three-step one.
    _fill_removed(data, 26, organ_remove_mask, radius=2)
    # These labels are mutually exclusive in one label map, so ``> 1`` is
    # unreachable. Use ``> 0`` to build the liver-vessel-tumor union LCC.
    hepatic_mass = (data == 26) | (data == 25) | (data == 1)
    retained_hepatic_mass = _keep_largest_binary(hepatic_mass)
    data[hepatic_mass & ~retained_hepatic_mass] = 200
    target_tumor &= retained_hepatic_mass
    for _ in range(3):
        _close_label(data, 1)
    return target_tumor, retained_hepatic_mass


def _refine_other_tumor(data: IntArray, target: int, removed: BoolArray) -> None:
    """Restore target tumor label 23 (lung) or 27 into voxels removed by cleanup near it, in place.

    For lung tumors, a dominant neighboring label in 28-32 is also re-closed.
    Raises ValueError for a lung tumor without labeled neighbors.
    """
    dilated = _dilate(data == target)
    if target == 23:
        neighbors = data[dilated & (data != target) & (data != 0)]
        if neighbors.size == 0:
            raise ValueError("lung tumor has no labeled neighboring tissue")
        values, counts = np.unique(neighbors, return_counts=True)
        mode = int(values[np.argmax(counts)])
        if mode in (28, 29, 30, 31, 32):
            dilated = _dilate(dilated)
            _fill_removed(data, mode, dilated & (data != target))
    dilated = _dilate(dilated)
    # The neighbor fill excludes the tumor. Its dilation is still valid
    # and reaches at most three voxels from it.
    data[dilated & removed] = target
    if target == 23:
        for organ in (28, 29, 30, 31, 32):
            for _ in range(3):
                _close_label(data, organ)


def suppress_non_largest_components[Scalar: np.generic](
    labels: NDArray[Scalar],
    target_labels: Sequence[int],
    *,
    default_value: int,
) -> NDArray[Scalar]:
    """Replace every non-largest 26-connected component of each target label."""

    result = labels.copy()
    _remove_fragments(result, target_labels, default_value=default_value)
    return result


def _remove_fragments[Scalar: np.generic](
    labels: NDArray[Scalar], target_labels: Sequence[int], *, default_value: int,
    removed: BoolArray | None = None,
) -> None:
    """Replace fragments in place, recording the removed voxels for tumor refinement."""
    for target in target_labels:
        mask = labels == target
        if not mask.any():
            continue
        mask &= ~_keep_largest_binary(mask)
        labels[mask] = default_value
        if removed is not None:
            removed |= mask


def _keep_largest_binary(mask: BoolArray) -> BoolArray:
    """Keep the largest 26-connected component of a binary mask."""
    return keep_largest_component(mask, connectivity=3, keep_ties=False)


def _dilate(mask: BoolArray) -> BoolArray:
    """Dilate a binary mask with 26-connectivity."""
    return _NDIMAGE.binary_dilation(mask, structure=_CONNECTIVITY_26, border_value=0)


def _erode(mask: BoolArray) -> BoolArray:
    """Erode a binary mask with 26-connectivity."""
    return _NDIMAGE.binary_erosion(mask, structure=_CONNECTIVITY_26, border_value=0)


def _region(mask: BoolArray, radius: int) -> tuple[slice, ...] | None:
    """Include every voxel reachable by the requested number of dilations."""
    bounds = binary_mask_slices(mask)
    if bounds is None:
        return None
    return tuple(slice(max(0, s.start - radius), s.stop + radius) for s in bounds)


def _close_label(labels: IntArray, target: int) -> None:
    """Add the two-pass closing to this label without removing boundary voxels."""
    mask = labels == target
    region = _region(mask, 1)
    if region is None:
        return
    # A dilation reaches one voxel beyond the box. The following erosion
    # cannot extend it, so the same halo covers both passes.
    mask = mask[region]
    for _ in range(2):
        mask = _erode(_dilate(mask))
    labels[region][mask] = target


def _fill_removed(labels: IntArray, target: int, removed: BoolArray, *, radius: int = 3) -> None:
    """Restore removed voxels reached by dilating this label."""
    if not removed.any():
        return
    mask = labels == target
    region = _region(mask, radius)
    if region is not None:
        expanded = _NDIMAGE.binary_dilation(
            mask[region], structure=_CONNECTIVITY_26, iterations=radius, border_value=0,
        )
        labels[region][expanded & removed[region]] = target


__all__ = ["postprocess_mask", "suppress_non_largest_components"]
