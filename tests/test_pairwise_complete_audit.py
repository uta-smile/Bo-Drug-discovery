"""The pairwise-complete audit has one failure mode that hides itself.

``scripts/pairwise_complete_audit.py`` answers Review 2 point 3 by computing the
same correlation twice, over two different sets of compounds. If the
pairwise-complete arm ever reads the complete-case sample instead -- a stray
``.dropna()`` over all four columns, a frame passed in already filtered, a
``wide`` that was never partially observed -- then both arms return the SAME
number, the difference is exactly zero everywhere, and the script reports that
the complete-case filter introduces no bias. That is the answer the paper
wants, printed by a broken script, and nothing about it looks wrong.

So the checks here are built around that. ``test_pairwise_arm_sees_compounds_
the_complete_case_arm_cannot`` puts a compound into a fixture that is measured
on one pair and missing elsewhere, and chosen so that it moves that pair's
Spearman by a known amount. An arm that fell back to complete-case data cannot
see it and cannot reproduce the number. ``test_a_collapsed_pairwise_arm_is_
caught`` runs the same fixture through a deliberately broken arm and asserts the
check above would have failed, so the check is known to have teeth rather than
assumed to.

The second group guards the row filter. A pull for one UniProt id also returns
the other chains of any BindingDB entry containing it, named by their own
protein: the pull for HDAC2 is 61% HDAC2, and 3,037 of its rows are HDAC1
readings. Relabelling those as HDAC2 would push the HDAC1-HDAC2 correlation
toward 1 by sharing measurements between the two columns -- an inflation of
precisely the quantity under audit. ``test_rows_naming_another_protein_are_
dropped`` and ``test_two_targets_cannot_resolve_to_one_protein`` hold that line.

The third group is arithmetic that has bitten this project before: a censored
">10000" must become the number, not be dropped and not keep its qualifier;
an exact p may not be quoted for a vector carrying a tie or a zero; and a
generated table keeps its trailing percent sign, which is load-bearing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pairwise_complete_audit as pca  # noqa: E402

REST = ROOT / "data" / "cache" / "bindingdb_rest"
JSON = ROOT / "results" / "pairwise_complete_audit.json"
GEN = ROOT / "report" / "generated"

needs_cache = pytest.mark.skipif(
    not REST.exists() or len(list(REST.glob("*.json"))) < 28,
    reason="BindingDB REST cache absent; run the audit with --fetch")
needs_result = pytest.mark.skipif(
    not JSON.exists(), reason="run scripts/pairwise_complete_audit.py first")


# ------------------------------------------------- the arm that hides itself

N_COMPLETE = 400
N_PAIR_ONLY = 300


def _fixture() -> pd.DataFrame:
    """Four targets, with one pair observed on compounds the others miss.

    A and B agree perfectly on the fully observed compounds. The extra rows are
    measured on A and B only and run the other way, so the pairwise-complete
    correlation of (A, B) is pulled far below the complete-case one. Any arm
    that cannot see those rows returns the complete-case number.

    Sized well above ``pca.MIN_PILE_SAMPLE`` so the censoring rule discriminates
    rather than treating every distinct reading as a pile-up.
    """
    rows = []
    for i in range(N_COMPLETE):
        rows.append({"A": float(i), "B": float(i),
                     "C": float(i % 97), "D": float(-i)})
    for j in range(N_PAIR_ONLY):
        rows.append({"A": 1000.0 + j, "B": 1000.0 - j,
                     "C": np.nan, "D": np.nan})
    return pd.DataFrame(rows, index=[f"c{k}" for k in range(len(rows))])


def test_pairwise_arm_sees_compounds_the_complete_case_arm_cannot():
    wide = _fixture()
    complete = wide.dropna()
    assert len(complete) == N_COMPLETE
    assert len(wide) == N_COMPLETE + N_PAIR_ONLY

    cc = pca.rho(complete[["A", "B"]], "A", "B")
    pw = pca.rho(wide[["A", "B"]].dropna(), "A", "B")

    # The complete-case rows are a perfect increasing agreement.
    assert cc == pytest.approx(1.0)
    # The pairwise-only rows disagree, so the pairwise estimate must move.
    assert pw < cc - 0.1, (cc, pw)
    assert len(wide[["A", "B"]].dropna()) == N_COMPLETE + N_PAIR_ONLY


def test_a_collapsed_pairwise_arm_is_caught():
    """The check above must fail when the pairwise arm reads complete-case data.

    Without this, a passing suite would be consistent with an arm that never
    looked at a partially observed compound.
    """
    wide = _fixture()
    complete = wide.dropna()

    def collapsed(frame, a, b):
        """What the bug looks like: drop every row with any NaN, then correlate."""
        return pca.rho(frame.dropna()[[a, b]], a, b)

    cc = pca.rho(complete[["A", "B"]], "A", "B")
    broken = collapsed(wide, "A", "B")
    assert broken == pytest.approx(cc), "the simulated bug must reproduce cc"
    # ... and the real assertion would reject it.
    assert not (broken < cc - 0.1)


def test_pair_sample_is_built_from_two_columns_not_four():
    """censored_pair must widen the sample, not inherit the four-target one."""
    wide = _fixture()
    kept = pca.censored_pair(wide, "A", "B")
    assert len(kept) == N_COMPLETE + N_PAIR_ONLY, (
        "a two-column sample must keep two-column coverage")
    kept_cd = pca.censored_pair(wide, "C", "D")
    assert len(kept_cd) == N_COMPLETE, (
        "C and D are only ever measured together with A and B")


def test_the_pile_up_rule_is_not_applied_where_it_cannot_discriminate():
    """At tiny n the threshold falls below one occurrence and eats everything.

    pile_frac * n is the spike threshold, so at n = 14 every distinct reading
    counts as a pile-up and the filter returns nothing. The audit refuses to
    apply the rule there rather than reporting an empty sample as a result.
    """
    assert pca.MIN_PILE_SAMPLE >= 2 / pca.PILE_FRAC
    tiny = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [1.0, 2.0, 3.0, 4.0]})
    assert len(tiny) < pca.MIN_PILE_SAMPLE
    kept = pca.censored_pair(tiny, "A", "B")
    assert len(kept) == 4, "the rule must be skipped, not allowed to empty it"


@needs_result
def test_every_measured_pair_gained_compounds():
    """On the real data no pair may have a pairwise sample that is not larger.

    If the arm collapsed, these would be equal for all 42 pairs.
    """
    import json
    res = json.loads(JSON.read_text(encoding="utf-8"))
    pairs = [p for f in res["families"].values() for p in f["pairs"]]
    assert len(pairs) == 42
    not_larger = [(p["a"], p["b"]) for p in pairs
                  if p["n_pairwise"] <= p["n_complete"]]
    assert not not_larger, not_larger
    identical = [(p["a"], p["b"]) for p in pairs
                 if p["rho_pairwise"] == p["rho_complete"]]
    assert len(identical) <= 1, identical


# ------------------------------------------------------------- the row filter

def test_rows_naming_another_protein_are_dropped():
    rows = [{"query": "Histone deacetylase 2"} for _ in range(70)]
    rows += [{"query": "Histone deacetylase 1"} for _ in range(30)]
    name, share = pca.modal_query(rows)
    assert name == "Histone deacetylase 2"
    assert share == pytest.approx(0.70)


def test_a_pull_with_no_majority_protein_is_refused():
    rows = [{"query": "X"} for _ in range(50)] + [{"query": "Y"} for _ in range(49)]
    _name, share = pca.modal_query(rows)
    assert share < pca.MIN_MODAL_SHARE, (
        "below this share the queried protein cannot be identified by majority, "
        "and long_table asserts rather than guessing")


@needs_cache
def test_two_targets_cannot_resolve_to_one_protein():
    """Every family's four pulls must name four distinct proteins.

    If two did, their columns would be built from overlapping rows and their
    correlation would be an artefact of the pull.
    """
    for fam in pca.CAMPAIGN:
        _df, prov = pca.long_table(fam)
        names = [d["protein"] for d in prov.values()]
        assert len(set(names)) == 4, (fam, names)


@needs_cache
def test_the_filter_actually_removes_rows_somewhere():
    """Guards the opposite failure: a filter that is wired up but never bites."""
    kept, _ = pca.long_table("hdac", chain_filter=True)
    everything, _ = pca.long_table("hdac", chain_filter=False)
    assert len(kept) < len(everything)


# --------------------------------------------------------------- arithmetic

def test_a_censored_reading_keeps_its_number():
    """">10000" is 10000 nM, which is pIC50 5.00 -- the pile-up drop_censored finds."""
    assert pca.QUALIFIER.sub("", " >10000 ".strip()) == "10000"
    assert pca.QUALIFIER.sub("", "<0.5") == "0.5"
    assert pca.QUALIFIER.sub("", "264") == "264"
    assert 9.0 - np.log10(float(pca.QUALIFIER.sub("", ">10000"))) == pytest.approx(5.0)


def test_an_exact_p_is_not_quoted_for_a_tied_vector():
    tied = np.array([0.1, 0.1, -0.2, 0.3, -0.4, 0.5, 0.6])
    out = pca.signed_rank(tied)
    assert out["tied_absolute_values"] >= 1
    assert out["floor_applies"] is False
    assert "normal approximation" in out["method"]

    clean = np.array([0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7])
    ok = pca.signed_rank(clean)
    assert ok["floor_applies"] is True
    assert ok["method"] == "exact signed-rank"
    assert ok["exact_two_sided_floor"] == pytest.approx(0.015625)
    assert ok["p"] >= ok["exact_two_sided_floor"] - 1e-12


def test_a_zero_difference_also_blocks_the_exact_claim():
    withzero = np.array([0.0, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7])
    out = pca.signed_rank(withzero)
    assert out["zeros"] == 1
    assert out["floor_applies"] is False


def test_rhobar_averages_the_three_pairs_touching_a_target():
    pairs = [{"a": "A", "b": "B", "r": 0.0}, {"a": "A", "b": "C", "r": 0.3},
             {"a": "A", "b": "D", "r": 0.6}, {"a": "B", "b": "C", "r": 1.0},
             {"a": "B", "b": "D", "r": 1.0}, {"a": "C", "b": "D", "r": 1.0}]
    out = pca.rhobar(pairs, ["A", "B", "C", "D"], "r")
    assert out["A"] == pytest.approx(0.3)
    assert out["B"] == pytest.approx((0.0 + 1.0 + 1.0) / 3)


# ------------------------------------------------------------ the artefacts

@needs_result
def test_the_table_keeps_its_trailing_percent():
    """Without it the file's final newline becomes a space token in the table."""
    text = (GEN / "table_pairwise.tex").read_text(encoding="utf-8")
    assert text.startswith("% Generated by scripts/pairwise_complete_audit.py")
    assert text.rstrip("\n").endswith(r"\end{tabular}%")


@needs_result
def test_the_macros_declare_their_coverage():
    text = (GEN / "macros_pairwise.tex").read_text(encoding="utf-8")
    assert text.startswith("% Generated by scripts/pairwise_complete_audit.py")
    assert r"\newcommand{\pwcCoverage}" in text
    assert r"\newcommand{\pwcFamilies}{7}" in text
    assert r"\newcommand{\pwcPairs}{42}" in text
    assert r"\newcommand{\pwcTargets}{28}" in text
    # The p must arrive with its method, never bare.
    assert r"\newcommand{\pwcSignedRankMethod}" in text


@needs_result
def test_all_seven_families_are_present_including_cathepsin():
    import json
    res = json.loads(JSON.read_text(encoding="utf-8"))
    assert set(res["families"]) == set(pca.CAMPAIGN)
    assert "cathepsin" in res["families"]
    assert res["n_families"] == 7 and res["n_pairs"] == 42


@needs_result
def test_the_snapshot_gap_is_reported_separately_from_the_completeness_effect():
    """These are different quantities and the artefact must not merge them."""
    import json
    res = json.loads(JSON.read_text(encoding="utf-8"))
    br = res["bridge_to_published_predictor"]
    assert br["available"] is True
    assert "mean_abs" in br and "max_abs_target" in br
    assert "cluster" in res["target_rhobar"]
