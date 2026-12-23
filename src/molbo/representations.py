"""Alternative molecular representations, as Gram matrices.

Reviewer 2 asked whether the findings hold under "an alternative molecular
kernel". Every GP in :mod:`molbo.surrogate` consumes a precomputed Gram
matrix rather than molecules, so a different representation needs a different
``K`` and no change to any model. This module builds those matrices and
nothing else: it does not fit, select, or touch the task covariance.

ONE THING VARIES. The representation enters only through ``K``. It must never
reach the task covariance, the acquisition rule, the history draw or the
seeds, or a difference between two runs would no longer be attributable to
the representation. In the campaign settings this sweep uses --
``history_cluster`` zero, ``seed_pool`` random, no scaffold split, no
auxiliary permutation -- ``K`` reaches selection only through the surrogate
fits, so that attribution holds. It is a property of those settings and not
of this module, which is why it is stated here rather than assumed.

``ecfp4`` IS THE CURRENT PATH, BIT FOR BIT. It calls the same two functions in
the same order that ``dense_block_campaign`` calls today, so switching the
default on is a no-op and every stored run reproduces exactly.

WHY MINMAX FOR COUNTS. The Tanimoto form in :func:`molbo.surrogate.
tanimoto_gram` is ``<x,y> / (|x|^2 + |y|^2 - <x,y>)``, which is PSD on binary
vectors. On count vectors that expression is a different object with no PSD
guarantee; it happens to come out PSD on the blocks measured here, but
"happened to" is not a kernel. MinMax, ``sum min / sum max``, is provably PSD
and coincides with Tanimoto exactly on binary input, so the count variant
uses it and the binary variants do not. They do not because the two agree
only up to float32 rounding -- about 3e-08 on this data -- and the binary
path must stay bit-identical to what is already on disk.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from .surrogate import fingerprint_matrix, tanimoto_gram

RDLogger.DisableLog("rdApp.*")

DEFAULT = "ecfp4"
"""The representation the study has used throughout, and this module's default.

Named rather than spelled so that a caller asking for the default cannot
drift from the campaign's own default by editing one of the two.
"""

_N_BITS = 2048
_MACCS_BITS = 167
"""RDKit returns MACCS as 167 bits: key 0 is unused padding, kept so that bit
``i`` is key ``i`` and an index never has to be shifted."""


def _mols(smiles_list):
    """Parsed molecules, ``None`` where a SMILES will not parse.

    An unparseable row becomes an all-zero feature vector, which
    :func:`molbo.surrogate.tanimoto_gram` already treats as similar to
    nothing including itself. That is the same convention
    :func:`molbo.surrogate.fingerprint_matrix` uses, so a row that is dropped
    from one representation is dropped from all of them and the comparison
    stays over one set of molecules.
    """
    return [Chem.MolFromSmiles(s) for s in smiles_list]


def _bits_from(generator, smiles_list, n_bits: int = _N_BITS) -> np.ndarray:
    out = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, mol in enumerate(_mols(smiles_list)):
        if mol is None:
            continue
        for bit in generator.GetFingerprint(mol).GetOnBits():
            out[i, bit] = 1.0
    return out


def ecfp4_matrix(smiles_list) -> np.ndarray:
    """The study's own features: ECFP4, 2048 bits, stereochemistry aware.

    Delegates to :func:`molbo.surrogate.fingerprint_matrix` rather than
    rebuilding the generator, so there is one definition of the default.
    """
    return fingerprint_matrix(smiles_list, n_bits=_N_BITS)


def ecfp6_matrix(smiles_list) -> np.ndarray:
    """ECFP6: the same construction at radius 3 instead of 2.

    Varies the size of the atom neighbourhood a feature summarises, and
    nothing else. Chirality is kept on to match
    :data:`molbo.chem.INCLUDE_CHIRALITY`, so radius is the only difference.
    """
    return _bits_from(rdFingerprintGenerator.GetMorganGenerator(
        radius=3, fpSize=_N_BITS, includeChirality=True), smiles_list)


def rdkit_path_matrix(smiles_list) -> np.ndarray:
    """RDKit path fingerprint: linear subgraphs instead of circular ones.

    Varies what a feature *is*. ECFP features are atom environments grown
    outward from a centre; these are paths through the molecular graph, so two
    molecules can share many paths while sharing few environments.
    """
    return _bits_from(rdFingerprintGenerator.GetRDKitFPGenerator(
        fpSize=_N_BITS), smiles_list)


def maccs_matrix(smiles_list) -> np.ndarray:
    """MACCS keys: a fixed list of expert-defined substructure questions.

    The furthest departure available here. The features are not learned from
    the molecule at all but asked of it, there are 166 of them rather than
    2048 hashed slots, and no hashing collision is possible.
    """
    out = np.zeros((len(smiles_list), _MACCS_BITS), dtype=np.float32)
    for i, mol in enumerate(_mols(smiles_list)):
        if mol is None:
            continue
        for bit in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
            out[i, bit] = 1.0
    return out


def ecfp4_count_matrix(smiles_list) -> np.ndarray:
    """ECFP4 features with their multiplicities instead of presence.

    Varies how often a substructure occurs, which the binary form discards.
    Float64 because :func:`minmax_gram` compares magnitudes rather than
    accumulating products, so there is no BLAS reason to narrow it.
    """
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=_N_BITS, includeChirality=True)
    out = np.zeros((len(smiles_list), _N_BITS), dtype=np.float64)
    for i, mol in enumerate(_mols(smiles_list)):
        if mol is None:
            continue
        counts = generator.GetCountFingerprint(mol).GetNonzeroElements()
        for bit, value in counts.items():
            out[i, bit] = float(value)
    return out


def minmax_gram(A: np.ndarray, B: np.ndarray = None,
                chunk: int = 48) -> np.ndarray:
    """MinMax (generalised Jaccard) similarity: ``sum min / sum max``.

    PSD for non-negative inputs, and identical to Tanimoto on binary ones.
    Chunked over rows because the elementwise form needs an ``(n, m, d)``
    intermediate that would not fit at these library sizes; the chunk only
    trades memory for loop overhead and never changes the result.

    A pair of all-zero rows has ``sum max == 0``; it scores zero rather than
    dividing, matching :func:`molbo.surrogate.tanimoto_gram`'s treatment of an
    unparseable molecule.
    """
    A = np.asarray(A, dtype=np.float64)
    B = A if B is None else np.asarray(B, dtype=np.float64)
    out = np.zeros((len(A), len(B)), dtype=np.float64)
    for start in range(0, len(A), chunk):
        block = A[start:start + chunk][:, None, :]
        lo = np.minimum(block, B[None, :, :]).sum(-1)
        hi = np.maximum(block, B[None, :, :]).sum(-1)
        out[start:start + chunk] = np.where(hi > 0, lo / np.where(hi > 0, hi, 1.0), 0.0)
    return out


REPRESENTATIONS: dict[str, dict] = {
    "ecfp4": {"features": ecfp4_matrix, "gram": tanimoto_gram,
              "axis": "the study's own representation"},
    "ecfp6": {"features": ecfp6_matrix, "gram": tanimoto_gram,
              "axis": "neighbourhood size: radius 3 rather than 2"},
    "rdkit": {"features": rdkit_path_matrix, "gram": tanimoto_gram,
              "axis": "feature shape: linear paths rather than circular environments"},
    "maccs": {"features": maccs_matrix, "gram": tanimoto_gram,
              "axis": "feature definition: 166 expert keys rather than hashed environments"},
    "ecfp4_count": {"features": ecfp4_count_matrix, "gram": minmax_gram,
                    "axis": "multiplicity: counts rather than presence"},
}
"""Every representation this study can run, and the axis each one varies.

The axis strings are for reporting. They are the reason a representation is in
the sweep, and a representation that cannot be given one differing from every
other is three variations of one idea rather than a test of generality.
"""


def gram(smiles_list, representation: str = DEFAULT) -> np.ndarray:
    """The Gram matrix for ``smiles_list`` under ``representation``.

    ``ecfp4`` reproduces ``dense_block_campaign``'s own two lines exactly.
    """
    if representation not in REPRESENTATIONS:
        raise ValueError(
            f"unknown representation {representation!r}; have "
            f"{', '.join(sorted(REPRESENTATIONS))}")
    spec = REPRESENTATIONS[representation]
    features = spec["features"](smiles_list)
    return spec["gram"](features, features)


__all__ = ["DEFAULT", "REPRESENTATIONS", "gram", "minmax_gram"]
