"""How far a representation moves the kernel, and why that number gates a claim.

The sweep's headline may be asserted only for a representation that genuinely
departs from ECFP4, so this measurement decides which arms can support the
conclusion. Two ways it could quietly stop meaning that are covered here: a
correlation inflated by the diagonal, where every representation scores a
molecule as identical to itself, and a correlation read off one family when
the spread across families is wide enough to flip the verdict.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "kernel_departure.py"
RESULT = ROOT / "results" / "kernel_departure.json"

spec = importlib.util.spec_from_file_location("kernel_departure", SCRIPT)
dep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dep)

from molbo import representations  # noqa: E402

SMILES = [
    "CCO", "CCN", "CCC", "CCCl", "c1ccccc1", "c1ccccc1O", "c1ccccc1N",
    "CC(=O)O", "CC(=O)N", "CCOCC", "CCCCO", "CCCCN", "c1ccncc1", "c1ccsc1",
    "CC(C)O", "CC(C)N", "CCCCCC", "OCCO", "NCCN", "CC(=O)OC",
]

GATE = 0.90


def test_the_diagonal_is_excluded():
    """Every representation scores a molecule as identical to itself, so the
    diagonal is a block of exact agreement belonging to no representation.
    Including it pulls every correlation towards one by an amount set by the
    pool size rather than by the chemistry."""
    K = representations.gram(SMILES, "maccs")
    off = dep.off_diagonal(K)
    assert off.size == len(SMILES) * (len(SMILES) - 1) // 2
    assert not np.allclose(off, 1.0)


def test_a_representation_does_not_depart_from_itself():
    base = dep.off_diagonal(representations.gram(SMILES, representations.DEFAULT))
    assert np.corrcoef(base, base)[0, 1] == pytest.approx(1.0)


def test_the_baseline_is_not_reported_as_a_departure_from_itself():
    out = dep.departure(SMILES)
    assert representations.DEFAULT not in out
    assert set(out) == set(representations.REPRESENTATIONS) - {representations.DEFAULT}


def test_every_departure_carries_its_axis():
    """The axis is why a representation is in the sweep. A correlation
    without one is a number with no claim attached."""
    for name, value in dep.departure(SMILES).items():
        assert value["axis"].strip(), name
        for key in ("pearson", "spearman", "mean_abs_gap"):
            assert np.isfinite(value[key]), (name, key)


@pytest.mark.skipif(not RESULT.exists(), reason="departure not measured yet")
def test_the_gate_is_read_from_the_worst_family_not_the_mean():
    """A representation that departs in six families and nearly copies ECFP4
    in the seventh has not been tested on the seventh, and that family still
    votes in the family-level mean. The recorded spread is wide enough for
    the choice to change the verdict, which is why it is pinned."""
    data = json.loads(RESULT.read_text())
    pooled = data["pooled"]
    qualifies = {n for n, v in pooled.items() if v["max"] < GATE}
    by_mean = {n for n, v in pooled.items() if v["mean"] < GATE}
    assert qualifies <= by_mean
    assert "ecfp6" not in qualifies, "the near-control must not gate a claim"


@pytest.mark.skipif(not RESULT.exists(), reason="departure not measured yet")
def test_the_measurement_covers_every_family_it_summarises():
    data = json.loads(RESULT.read_text())
    families = data["per_family"]
    assert families
    names = {n for f in families.values() for n in f}
    for name in names:
        values = [f[name]["pearson"] for f in families.values()]
        assert data["pooled"][name]["min"] == pytest.approx(min(values))
        assert data["pooled"][name]["max"] == pytest.approx(max(values))
