"""Record pinned upstream CT intensity decisions on contrast CT crops."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

REVISION = "5cb04e82fed71f2fe64a2617ab695be1f5a37fea"
ROOT = Path(__file__).resolve().parents[1]


class RecordingOptions(Protocol):
    source: Path


class CtQcCaseModule(Protocol):
    def ct_qc_case(
        self, case: str
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int16]]: ...


class UpstreamQcModule(Protocol):
    def is_outlier(
        self,
        statistics: object,
        image: npt.NDArray[np.float64],
        labels: npt.NDArray[np.int16],
        label_ids: dict[str, list[int]],
    ) -> object: ...


def _json_scalar(value: object) -> object:
    return cast(object, value.item()) if isinstance(value, np.generic) else value


def main() -> None:
    """Run the unmodified pinned source and save scalar results, not images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = cast(RecordingOptions, parser.parse_args())
    revision = subprocess.run(
        ["git", "-C", str(args.source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != REVISION:
        raise ValueError(f"Expected upstream {REVISION}, got {revision}")
    subprocess.run(
        [
            "git",
            "-C",
            str(args.source),
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "scripts/quality_check.py",
            "configs/image_median_statistics_ct.json",
        ],
        check=True,
        capture_output=True,
    )
    spec = importlib.util.spec_from_file_location(
        "upstream_qc", args.source / "scripts/quality_check.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load upstream QC implementation")
    raw_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(raw_module)
    module = cast(UpstreamQcModule, raw_module)
    sys.path.insert(0, str(ROOT / "tests"))
    qc_cases = cast(CtQcCaseModule, importlib.import_module("ct_qc_cases"))
    statistics = cast(
        object,
        json.loads((args.source / "configs/image_median_statistics_ct.json").read_text()),
    )
    # Only source-annotated liver and tumor occur in these masks; other regions
    # are absent and must retain the upstream no-samples behavior.
    label_ids = {"liver": [1], "hepatic tumor": [26]}
    cases: dict[str, object] = {}
    for name in ("accept", "reject", "boundary", "nan"):
        image, labels = qc_cases.ct_qc_case(name)
        cases[name] = module.is_outlier(statistics, image, labels, label_ids)
    payload: dict[str, object] = {
        "source_revision": REVISION,
        "source": "HCC-TACE-Seg contrast CT, liver and tumor",
        "cases": cases,
    }
    destination = ROOT / "tests/fixtures/ct_qc_reference.json"
    destination.write_text(
        json.dumps(
            payload,
            indent=2,
            default=_json_scalar,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
