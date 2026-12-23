"""``--representation`` varies one thing, and the campaign still reproduces.

Two properties decide whether a kernel sweep measures anything. The default
has to stay the computation every stored run used, or the comparison has no
baseline. And the representation has to reach the campaign only through the
similarity matrix, because a flag that also moved the task covariance would
leave every difference between two runs unattributable.

The second is checked by running the real ``run_campaign`` under two
genuinely different kernels and recording every covariance model it builds,
rather than by reading the source and trusting it. A source check cannot see
a setting that arrives through a default, a closure or a mutated attribute.
"""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dense_block_campaign.py"
SOURCE = SCRIPT.read_text(encoding="utf-8")

spec = importlib.util.spec_from_file_location("dense_block_campaign", SCRIPT)
camp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(camp)

from molbo import representations  # noqa: E402

SMILES = [
    "CCO", "CCN", "CCC", "CCCl", "c1ccccc1", "c1ccccc1O", "c1ccccc1N",
    "CC(=O)O", "CC(=O)N", "CCOCC", "CCCCO", "CCCCN", "c1ccncc1", "c1ccsc1",
    "CC(C)O", "CC(C)N", "CCCCCC", "OCCO", "NCCN", "CC(=O)OC",
    "c1ccc2ccccc2c1", "C1CCCCC1", "CC(C)(C)O", "FC(F)(F)c1ccccc1",
]


# ---------------------------------------------------------------------------
# the default path is still the stored path

def test_the_campaign_builds_its_kernel_only_through_the_representation_layer():
    """One route to a Gram matrix. A surviving direct call would be a second
    one, and the flag would silently not apply to it."""
    assert "representations.gram(" in SOURCE
    assert "tanimoto_gram(" not in SOURCE
    assert "fingerprint_matrix(" not in SOURCE


def test_the_default_is_taken_from_the_registry_rather_than_retyped():
    """A literal would drift the day the module's default moved, and the two
    would disagree with nothing to notice."""
    assert "default=representations.DEFAULT" in SOURCE
    assert 'default="ecfp4"' not in SOURCE


def test_the_default_representation_reproduces_the_campaigns_own_kernel():
    from molbo.surrogate import fingerprint_matrix, tanimoto_gram
    X = fingerprint_matrix(SMILES)
    assert np.array_equal(representations.gram(SMILES, representations.DEFAULT),
                          tanimoto_gram(X, X))


# ---------------------------------------------------------------------------
# one thing varies

def test_run_campaign_cannot_be_told_which_representation_was_used():
    """It receives ``K`` already built and no argument namespace, so the
    representation has no route into it other than the matrix itself."""
    params = set(camp.run_campaign.__code__.co_varnames[
        :camp.run_campaign.__code__.co_argcount
        + camp.run_campaign.__code__.co_kwonlyargcount])
    for forbidden in ("args", "representation", "smiles", "features"):
        assert forbidden not in params, forbidden


@pytest.mark.parametrize("arm", ["mt", "mt_free"])
def test_the_task_covariance_is_the_same_under_two_different_kernels(
        monkeypatch, arm):
    """The constraint, measured. Every covariance model the campaign builds
    is recorded with the settings it was given, under the study's own kernel
    and under the furthest departure available. The two lists must agree: the
    kernel changes what the model is fitted ON, never what it is."""
    seen: list[tuple] = []
    real = camp.CoregionalisedGP

    class Recording(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            seen.append((tuple(self.rho_grid), self.structure,
                         getattr(self, "passes", None)))

    monkeypatch.setattr(camp, "CoregionalisedGP", Recording)

    rng_values = np.random.default_rng(7)
    y = rng_values.normal(size=len(SMILES))
    aux_idx = [np.arange(0, 8)]
    aux_val = [rng_values.normal(size=8)]

    counts = []
    for name in ("ecfp4", "maccs"):
        seen.clear()
        K = representations.gram(SMILES, name)
        camp.run_campaign(
            K, y, aux_idx, aux_val, arm=arm, budget=6, batch=3, n_init=4,
            k=3, acquisition="ei", rng=np.random.default_rng(0))
        counts.append(list(seen))

    assert counts[0], "no covariance model was built, so nothing was tested"
    assert counts[0] == counts[1]


def test_the_flag_is_never_read_beside_a_covariance_setting():
    """Source-level companion to the measurement above. It cannot prove the
    absence of a route, but it catches the obvious one cheaply."""
    tree = ast.parse(SOURCE)
    covariance = {"rho_grid", "structure", "passes", "CoregionalisedGP"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        text = ast.dump(node)
        if "representation" in text:
            assert not (covariance & set(
                kw.arg for kw in node.keywords if kw.arg)), ast.unparse(node)


def test_an_unknown_representation_is_refused_before_any_work_starts():
    """``choices`` means a typo costs nothing. Without it the run would load
    a block first and fail minutes later, or worse, not fail at all."""
    out = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--representation", "ecfp8"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode != 0
    assert "ecfp8" in out.stderr
    assert "--representation" in out.stderr


# ---------------------------------------------------------------------------
# provenance

def test_the_representation_is_recorded_only_when_it_is_not_the_default():
    """Every artefact written before this flag existed must stay byte
    -identical to a rerun, which it cannot be if a new key appears in it.
    The file already applies this rule to the permutation radius."""
    assert '"representation": args.representation' in SOURCE
    assert "if args.representation != representations.DEFAULT" in SOURCE
