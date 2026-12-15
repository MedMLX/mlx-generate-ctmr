"""Record pinned upstream archive augmentation on contrast CT annotations."""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as functional
from medmlx_core.volumes import read_volume
from monai.transforms.spatial.array import Rand3DElastic, RandZoom
from monai.utils.misc import ensure_tuple_rep

from mlx_generate_ctmr._arrays import HostArray

REVISION = "5cb04e82fed71f2fe64a2617ab695be1f5a37fea"


class RecordingOptions(Protocol):
    source: Path
    ct: Path | None
    mask: Path | None
    tumor: Path | None
    output: Path


TumorAugFn = Callable[[torch.Tensor, tuple[int, ...], int], torch.Tensor]
BodyAugFn = Callable[[torch.Tensor, int], torch.Tensor]
SavezFn = Callable[..., None]


def _resolve_volume_path(cli: Path | None, env_var: str, parser: argparse.ArgumentParser) -> Path:
    raw = os.environ.get(env_var, "")
    resolved = cli if cli is not None else (Path(raw) if raw else None)
    if resolved is None:
        parser.error(f"Pass volume flag or set {env_var}")
    return resolved


def main() -> None:
    """Execute the source liver and body paths on CPU using paired scan masks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ct", type=Path, default=None)
    parser.add_argument("--mask", type=Path, default=None)
    parser.add_argument("--tumor", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("work/real-reference"))
    args = cast(RecordingOptions, parser.parse_args())
    ct_path = _resolve_volume_path(args.ct, "MEDMLX_TEST_CT", parser)
    mask_path = _resolve_volume_path(args.mask, "MEDMLX_TEST_MASK", parser)
    tumor_path = _resolve_volume_path(args.tumor, "MEDMLX_TEST_TUMOR", parser)
    head = subprocess.run(
        ["git", "-C", str(args.source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != REVISION:
        raise ValueError(f"Expected upstream {REVISION}, got {head}")
    subprocess.run(
        [
            "git",
            "-C",
            str(args.source),
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "scripts/augmentation.py",
        ],
        check=True,
        capture_output=True,
    )
    path = args.source / "scripts/augmentation.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    names = {"erode3d", "dilate3d", "augmentation_tumor_liver", "augmentation_body"}
    definitions: list[ast.stmt] = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in definitions if isinstance(node, ast.FunctionDef)} != names:
        raise ValueError("Pinned augmentation definitions are incomplete")
    scope: dict[str, object] = {
        "np": np,
        "torch": torch,
        "F": functional,
        "Rand3DElastic": Rand3DElastic,
        "RandZoom": RandZoom,
        "ensure_tuple_rep": ensure_tuple_rep,
    }
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    region = (slice(100, 148), slice(210, 258), slice(45, 93))
    ct = np.asarray(read_volume(ct_path, role="ct", dtype=None).data, dtype=np.float32)[region]
    liver = np.asarray(read_volume(mask_path, role="liver", dtype=None).data)[region] > 0
    tumor = np.asarray(read_volume(tumor_path, role="tumor", dtype=None).data)[region] > 0
    labels = np.where(ct > -500, 200, 0).astype(np.int16)
    labels[liver] = 1
    labels[tumor] = 26
    outputs: dict[str, HostArray] = {"source_revision": np.asarray([REVISION])}
    torch.set_num_threads(1)
    from_numpy = cast("Callable[[HostArray], torch.Tensor]", vars(torch)["from_numpy"])
    aug_tumor = cast("Callable[..., torch.Tensor]", scope["augmentation_tumor_liver"])
    aug_body = cast("Callable[..., torch.Tensor]", scope["augmentation_body"])

    def _cuda_identity(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    for case in (0, 26):
        mask = labels.copy()
        if case == 0:
            mask[mask == 26] = 1
        tensor = from_numpy(mask.copy())[None, None]
        # Upstream hard-codes CUDA for its spatial transform; CPU executes the same
        # pinned MONAI reference when CUDA is unavailable on the recording host.
        with patch.object(torch.Tensor, "cuda", _cuda_identity), torch.no_grad():
            if case == 26:
                result = aug_tumor(tensor, mask.shape, random_seed=4)
            else:
                result = aug_body(tensor, random_seed=4)
        outputs[f"input_{case}"] = mask
        outputs[f"output_{case}"] = result.cpu().numpy().squeeze().astype(np.int16)
    args.output.mkdir(parents=True, exist_ok=True)
    savez = cast(SavezFn, np.savez_compressed)
    savez(args.output / "archive_augmentation_source.npz", allow_pickle=False, **outputs)


if __name__ == "__main__":
    main()
