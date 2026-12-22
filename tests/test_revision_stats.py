"""Focused checks for saved-data C5 inference."""
import json

import pytest

from scripts.revision_stats import c5, holm, summary


def test_holm_monotone_and_labelled():
    assert holm({"c": .04, "a": .01, "b": .03}) == {
        "a": .03, "b": .06, "c": .06}


def test_signflip_uses_family_count_and_loo():
    result = summary([1, 2, 3, 4, 5, 6])
    assert result["p_signflip"] == pytest.approx(2 / 64)
    assert result["loo_range"] == pytest.approx([3, 4])
    assert result["n"] == 6
    assert summary([0, 0, 0])["p_signflip"] == 1


def test_c5_is_paired_difference_of_design_effects(tmp_path):
    arms = ("stl", "stl_avoid", "mt", "pooled", "basis")
    for fam in ("one", "two"):
        for q in ("q0", "q1"):
            for design in ("uniform", "pref1"):
                shifted = design == "pref1"
                cell = {"arms": {arm: {"recall": [0.2, 0.4],
                                       "auc": [0.3, 0.5]} for arm in arms}}
                if shifted:
                    cell["arms"]["stl"]["recall"] = [0.3, 0.5]
                    cell["arms"]["basis"]["recall"] = [0.4, 0.6]
                    cell["arms"]["mt"]["recall"] = [0.35, 0.55]
                (tmp_path / f"fam_{fam}_{design}_{q}.json").write_text(json.dumps(cell))
    result = c5(root=tmp_path, families=("one", "two"))
    assert result["design_effects"]["q0"]["basis"]["mean"] == pytest.approx(10)
    assert result["interactions"]["q0"]["basis_minus_mt"]["mean"] == pytest.approx(5)
    assert result["interactions"]["q0"]["basis_minus_mt"]["n"] == 2
    assert result["interactions"]["q0"]["basis_minus_mt"]["p_holm_3"] == 1


def test_missing_alternative_recall_threshold_is_rejected():
    with pytest.raises(ValueError, match="recall and auc"):
        c5("recall_at_20")
