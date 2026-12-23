"""Alternative molecular representations, and the conditions a sweep over them
has to meet before its result means anything.

Three failures here would each manufacture a conclusion rather than measure
one. If ``ecfp4`` stopped reproducing the campaign's own kernel, every stored
run would silently cease to be the baseline the comparison is against. If a
representation could carry a covariance setting, a difference between two arms
would no longer be attributable to the representation. And if an alternative
produced the same Gram matrix as the default, "the gain survives it" would be
a statement about nothing. The tests are grouped in that order.

The weaker properties -- symmetry, bounds, positive semidefiniteness -- are
here because a similarity matrix that fails any of them is not a kernel, and a
GP fitted on one is not reporting what it claims to.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

from molbo import representations as rep
from molbo.surrogate import fingerprint_matrix, tanimoto_gram

SMILES = [
    "CCO", "CCN", "CCC", "CCCl", "c1ccccc1", "c1ccccc1O", "c1ccccc1N",
    "CC(=O)O", "CC(=O)N", "CCOCC", "CCCCO", "CCCCN", "c1ccncc1", "c1ccsc1",
    "CC(C)O", "CC(C)N", "CCCCCC", "OCCO", "NCCN", "CC(=O)OC",
    "c1ccc2ccccc2c1", "C1CCCCC1", "CC(C)(C)O", "FC(F)(F)c1ccccc1",
]

NAMES = sorted(rep.REPRESENTATIONS)
BINARY = ["ecfp4", "ecfp6", "rdkit", "maccs"]
COUNTS = ["ecfp4_count"]


@pytest.fixture(scope="module")
def grams():
    """Every representation's Gram matrix over one fixed molecule set.

    Module scope because building five fingerprint sets is the slow part and
    none of these tests mutate the result.
    """
    return {name: rep.gram(SMILES, name) for name in NAMES}


@pytest.fixture(scope="module")
def features():
    return {name: rep.REPRESENTATIONS[name]["features"](SMILES)
            for name in NAMES}


def _code_identifiers(module) -> set[str]:
    """Every name the module's *code* references, docstrings excluded.

    A plain substring search over the source cannot tell a prose mention of
    the acquisition rule from an import of it, and would fail on the module
    docstring that explains why the coupling is forbidden. Parsing instead
    means the guard fires on the thing it names.
    """
    tree = ast.parse(inspect.getsource(module))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.update(node.name.split("."))
            names.add(node.name)
            if node.asname:
                names.add(node.asname)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.update(node.module.split("."))
            names.add(node.module)
    return names


# --------------------------------------------------------------------------
# 1. The default path is the campaign's path, bit for bit.
# --------------------------------------------------------------------------

def test_ecfp4_reproduces_the_campaigns_own_two_lines_exactly():
    """``dense_block_campaign`` builds ``K`` with these two calls. Routing it
    through this module must not change a single bit, or every run already on
    disk stops being the baseline this sweep compares against."""
    X = fingerprint_matrix(SMILES)
    expected = tanimoto_gram(X, X)
    assert np.array_equal(rep.gram(SMILES, "ecfp4"), expected)


def test_the_default_is_ecfp4():
    assert rep.DEFAULT == "ecfp4"


def test_calling_gram_without_a_name_gives_the_default():
    """A caller that omits the representation must get the study's own, so an
    un-migrated call site cannot quietly change kernel."""
    assert np.array_equal(rep.gram(SMILES), rep.gram(SMILES, rep.DEFAULT))


def test_the_default_name_exists_in_the_registry():
    assert rep.DEFAULT in rep.REPRESENTATIONS


def test_ecfp4_features_are_the_surrogates_own_features():
    assert np.array_equal(rep.REPRESENTATIONS["ecfp4"]["features"](SMILES),
                          fingerprint_matrix(SMILES))


# --------------------------------------------------------------------------
# 2. One thing varies: the representation cannot reach the task covariance.
# --------------------------------------------------------------------------

def test_a_registry_entry_can_hold_nothing_but_features_gram_and_axis():
    """The structural form of the constraint. A representation that could
    carry a ``rho_grid`` or a ``structure`` would let one flag change two
    things, and no contrast in the sweep would be attributable."""
    for name, spec in rep.REPRESENTATIONS.items():
        assert set(spec) == {"features", "gram", "axis"}, name


def test_the_module_never_references_the_task_covariance():
    """Source-level guard. The campaign-side version of this test lives with
    the flag; this one keeps the module itself free of the coupling.

    The module docstring is free to discuss the covariance -- explaining why
    the coupling is forbidden is not the coupling.
    """
    names = _code_identifiers(rep)
    for forbidden in ("CoregionalisedGP", "rho_grid", "structure",
                      "TASK_RHO_GRID", "SIGNED_RHO_GRID"):
        assert forbidden not in names, forbidden


def test_the_import_guard_sees_the_imports_that_are_there():
    """Without this, the two guards above would pass just as well against a
    parser that returned nothing."""
    names = _code_identifiers(rep)
    for present in ("tanimoto_gram", "fingerprint_matrix", "MACCSkeys",
                    "rdFingerprintGenerator", "surrogate", "numpy"):
        assert present in names, present


def test_gram_takes_only_molecules_and_a_representation_name():
    """No ``**kwargs``, so a model setting cannot be smuggled through the one
    function the campaign will call."""
    params = inspect.signature(rep.gram).parameters
    assert list(params) == ["smiles_list", "representation"]
    assert all(p.kind is not inspect.Parameter.VAR_KEYWORD
               for p in params.values())


def test_the_module_references_no_model():
    """It may use the default feature builder and the default kernel. It may
    not touch anything that fits, selects, or scores."""
    names = _code_identifiers(rep)
    for forbidden in ("SelectionAwareGP", "BasisTransferGP", "acquisition",
                      "expected_improvement", "fit_gram", "predict_gram"):
        assert forbidden not in names, forbidden


# --------------------------------------------------------------------------
# 3. The alternatives are alternatives.
# --------------------------------------------------------------------------

def test_every_alternative_differs_from_the_default(grams):
    """A representation whose Gram matrix equals ECFP4's tests nothing. This
    does not ask *how far* each departs -- that is measured and reported, not
    asserted -- only that each departs at all."""
    base = grams["ecfp4"]
    for name in NAMES:
        if name == "ecfp4":
            continue
        assert not np.allclose(grams[name], base, atol=1e-6), name


def test_no_two_representations_collapse_onto_each_other(grams):
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            assert not np.allclose(grams[a], grams[b], atol=1e-6), (a, b)


def test_every_representation_states_a_distinct_axis():
    """Two entries varying the same axis are two variations of one idea, not
    two tests of generality."""
    axes = [spec["axis"] for spec in rep.REPRESENTATIONS.values()]
    assert len(set(axes)) == len(axes)
    assert all(axis.strip() for axis in axes)


# --------------------------------------------------------------------------
# 4. Each one is a kernel.
# --------------------------------------------------------------------------

def test_every_gram_is_square_and_sized_by_the_molecule_set(grams):
    for name, K in grams.items():
        assert K.shape == (len(SMILES), len(SMILES)), name


def test_every_gram_is_symmetric(grams):
    for name, K in grams.items():
        assert np.allclose(K, K.T, atol=1e-6), name


def test_every_gram_is_positive_semidefinite(grams):
    """A GP fitted on an indefinite similarity matrix is not a GP. The
    tolerance is the one :class:`molbo.surrogate.CoregionalisedGP` already
    uses for its own PSD gate."""
    for name, K in grams.items():
        assert np.linalg.eigvalsh((K + K.T) / 2).min() >= -1e-8, name


def test_every_similarity_lies_in_the_unit_interval(grams):
    for name, K in grams.items():
        assert K.min() >= -1e-9, name
        assert K.max() <= 1.0 + 1e-9, name


def test_no_test_molecule_is_featureless(features):
    """Guards the next test against being vacuous: a molecule with no bits set
    would be excused from the unit-diagonal check rather than tested by it."""
    for name, X in features.items():
        assert (X.sum(axis=1) > 0).all(), name


def test_a_molecule_is_identical_to_itself(grams):
    for name, K in grams.items():
        assert np.allclose(np.diag(K), 1.0, atol=1e-6), name


# --------------------------------------------------------------------------
# 5. MinMax is used where it is needed and nowhere else.
# --------------------------------------------------------------------------

def test_binary_representations_use_the_studys_own_kernel():
    """Not MinMax, though MinMax agrees with it on binary input. The two agree
    only up to float32 rounding, and the binary path has to stay bit-identical
    to the runs already on disk."""
    for name in BINARY:
        assert rep.REPRESENTATIONS[name]["gram"] is tanimoto_gram, name


def test_the_count_representation_uses_minmax():
    """Tanimoto's expression has no PSD guarantee on count vectors. It came
    out PSD on the blocks measured here, which is not the same as being a
    kernel."""
    for name in COUNTS:
        assert rep.REPRESENTATIONS[name]["gram"] is rep.minmax_gram, name


def test_minmax_agrees_with_tanimoto_on_binary_input():
    X = fingerprint_matrix(SMILES)
    assert np.allclose(rep.minmax_gram(X, X), tanimoto_gram(X, X), atol=1e-6)


def test_minmax_chunking_never_changes_the_answer():
    """The chunk size trades memory for loop overhead. If it changed the
    result it would be a parameter of the kernel instead."""
    X = fingerprint_matrix(SMILES)
    reference = rep.minmax_gram(X, X, chunk=len(X))
    for chunk in (1, 3, 7, 1000):
        assert np.array_equal(rep.minmax_gram(X, X, chunk=chunk), reference)


def test_minmax_scores_a_pair_of_empty_rows_zero_rather_than_dividing():
    empty = np.zeros((2, 4), dtype=np.float64)
    K = rep.minmax_gram(empty, empty)
    assert np.isfinite(K).all()
    assert np.array_equal(K, np.zeros((2, 2)))


def test_minmax_defaults_its_second_argument_to_the_first():
    X = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]])
    assert np.array_equal(rep.minmax_gram(X), rep.minmax_gram(X, X))


def test_minmax_on_counts_is_psd():
    X = rep.ecfp4_count_matrix(SMILES)
    K = rep.minmax_gram(X, X)
    assert np.linalg.eigvalsh((K + K.T) / 2).min() >= -1e-8


def test_counts_are_not_merely_the_binary_vectors(features):
    """If no molecule in the set repeated a substructure, the count variant
    would be the binary one and its axis would be unvaried."""
    X = features["ecfp4_count"]
    assert (X > 1).any()


# --------------------------------------------------------------------------
# 6. Shapes, failures, and determinism.
# --------------------------------------------------------------------------

def test_feature_widths_are_what_each_representation_claims(features):
    assert features["ecfp4"].shape[1] == 2048
    assert features["ecfp6"].shape[1] == 2048
    assert features["rdkit"].shape[1] == 2048
    assert features["ecfp4_count"].shape[1] == 2048
    assert features["maccs"].shape[1] == 167


def test_an_unparseable_molecule_becomes_an_empty_row_rather_than_an_error():
    """The campaign's blocks are curated, so this should never fire in
    practice. It is here so that if one ever does, every representation drops
    the same row and the comparison stays over one molecule set."""
    dirty = SMILES[:4] + ["not-a-molecule"] + SMILES[4:8]
    for name in NAMES:
        X = rep.REPRESENTATIONS[name]["features"](dirty)
        assert X.shape[0] == len(dirty), name
        assert X[4].sum() == 0, name
        K = rep.gram(dirty, name)
        assert np.isfinite(K).all(), name
        assert K[4, 4] == 0.0, name


def test_an_unknown_representation_says_which_ones_exist():
    with pytest.raises(ValueError) as excinfo:
        rep.gram(SMILES, "ecfp8")
    message = str(excinfo.value)
    assert "ecfp8" in message
    for name in NAMES:
        assert name in message


def test_building_the_same_representation_twice_gives_the_same_matrix():
    """No randomness, no hash seed dependence, no RDKit global state: a sweep
    whose kernel moved between two runs would attribute the difference to the
    arm."""
    for name in NAMES:
        assert np.array_equal(rep.gram(SMILES, name), rep.gram(SMILES, name))


def test_an_empty_molecule_list_gives_an_empty_matrix():
    for name in NAMES:
        assert rep.gram([], name).shape == (0, 0), name
