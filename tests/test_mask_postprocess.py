"""MAISI label cleanup preserves connectivity, ordering and support at image edges."""

import numpy as np
import pytest

from mlx_generate_ctmr.mask_postprocess import postprocess_mask, suppress_non_largest_components


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_closing_reaches_the_organ_edge_and_preserves_the_volume_face(axis: int) -> None:
    # The missing voxel is on the edge of the organ's bounding box. Closing
    # without a halo leaves the gap. Eroding the whole label loses the x=0 face.
    labels = np.full((13, 15, 17), 200, dtype=np.int16)
    labels[:6, 3:9, 4:11] = 1
    expected = labels.copy()
    labels[2, 3, 7] = 200
    labels[10, 12, 13] = 1
    source = np.moveaxis(labels, 0, axis)
    source.setflags(write=False)
    actual = postprocess_mask(source, target_tumor_label=None)
    np.testing.assert_array_equal(actual, np.moveaxis(expected, 0, axis), strict=True)


def test_diagonal_contact_and_equal_component_order() -> None:
    labels = np.zeros((9, 8, 7), dtype=np.uint8, order="F")
    labels[1, 6, 5] = labels[2, 5, 4] = 4
    labels[6:8, 1, 2] = 4
    labels[4, 2, 1] = 1
    expected = labels.copy()
    expected[6:8, 1, 2] = 200
    labels.setflags(write=False)
    actual = suppress_non_largest_components(labels, (4, 3, 4), default_value=200)
    np.testing.assert_array_equal(actual, expected, strict=True)
