"""Z3 SMT2 proof verification tests."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).resolve().parent
PROOFS = (
    PROOFS_DIR / "rflow_schedule.smt2",
    PROOFS_DIR / "decode_coverage.smt2",
)


@pytest.mark.parametrize("proof", PROOFS, ids=[path.stem for path in PROOFS])
def test_smt2_proof_is_unsat(proof: Path) -> None:
    """Every safety/coverage proof obligation must return unsat within timeout."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not installed")
    completed = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert lines == ["unsat"], f"{proof.name} returned {completed.stdout!r} {completed.stderr!r}"
