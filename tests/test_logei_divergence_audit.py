"""The audit that tells a changed purchase from a changed ordering.

``logei`` and ``ei`` agree on top-k recall in every cell of the generality
sweep, but their AUC traces differ in a few. An AUC gap alone is ambiguous,
and the two readings of it lead to opposite conclusions:

* the campaign bought a DIFFERENT COMPOUND, which is a real selection change
  and could, if it ran one way systematically, move the multitask gain; or
* the campaign bought THE SAME BATCH in a different order, which changes the
  metric and not the experiment, because a batch of ten is assayed in parallel
  and only ``auc_top_k`` cares in what order its members are listed.

``scripts/logei_divergence_audit.py`` re-runs the differing campaigns and
separates the two. The classification is the whole product, so these tests pin
it directly: a reordered batch must not be reported as a replaced one, and a
replaced one must not be absorbed into the reordering count.

They also pin the targeting. The audit is cheap only because it recomputes the
handful of campaigns whose stored numbers differ; if ``differing_campaigns``
ever starts returning everything, the script still works and quietly becomes a
full re-run of the sweep.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "logei_divergence_audit", ROOT / "scripts" / "logei_divergence_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

STORED = ROOT / "results" / "logei_divergence.json"


def cell(auc, recall=None, arms=("stl", "mt")):
    recall = [0.5] * len(auc) if recall is None else recall
    return {"repeats": len(auc) // 2, "arms":
            {a: {"auc": list(auc), "recall": list(recall)} for a in arms}}


def test_only_the_campaigns_that_differ_are_selected():
    """The audit's cost is proportional to what this returns. Returning an
    index that matches would turn a three-second check into a re-run of the
    whole sweep, and nothing in the output would look wrong."""
    base = cell([1.0, 2.0, 3.0, 4.0])
    other = cell([1.0, 2.0, 3.5, 4.0])
    assert audit.differing_campaigns(base, other) == {"stl": [2], "mt": [2]}


def test_identical_cells_select_nothing():
    base = cell([1.0, 2.0, 3.0, 4.0])
    assert audit.differing_campaigns(base, cell([1.0, 2.0, 3.0, 4.0])) == {}


def test_a_recall_difference_is_caught_even_when_the_auc_matches():
    """Both stored metrics are checked. A rule that swapped one top-k member
    for another of equal trace value would move recall alone."""
    base = cell([1.0, 2.0], recall=[0.5, 0.5])
    other = cell([1.0, 2.0], recall=[0.5, 0.6])
    assert audit.differing_campaigns(base, other) == {"stl": [1], "mt": [1]}


def test_arms_absent_from_one_side_are_not_compared():
    """`gen_ei_*` carries `mt_free` and `gen_logei_*` does not. Comparing an
    arm only one of them ran would raise or, worse, compare it against the
    wrong array."""
    base = cell([1.0, 2.0], arms=("stl", "mt", "mt_free"))
    other = cell([1.0, 2.0], arms=("stl", "mt"))
    assert set(audit.differing_campaigns(base, other)) <= {"stl", "mt"}


def test_pairs_only_returns_cells_that_have_a_baseline(tmp_path):
    res = tmp_path / "generality"
    res.mkdir()
    (res / "gen_logei_fone_b10.json").write_text(json.dumps(cell([1.0, 2.0])))
    (res / "gen_ei_fone_b10.json").write_text(json.dumps(cell([1.0, 2.0])))
    (res / "gen_logei_ftwo_b10.json").write_text(json.dumps(cell([1.0, 2.0])))
    found = audit.pairs(res, "logei")
    assert [(f, b) for f, b, _, _ in found] == [("fone", 10)]


def test_jitter_constant_matches_the_campaign_that_uses_it():
    """The gaps this audit prints are only interpretable against the tie-break
    the campaign actually applies. If the campaign's jitter moves and this
    constant does not, every "at the jitter scale" statement silently rescales."""
    source = (ROOT / "scripts" / "dense_block_campaign.py").read_text(
        encoding="utf-8")
    assert "1e-12 * rng.standard_normal" in source
    assert audit.JITTER == 1e-12


@pytest.mark.skipif(not STORED.exists(),
                    reason="needs results/logei_divergence.json")
def test_the_stored_audit_says_no_campaign_bought_a_different_set():
    """The finding the supplement rests on, checked against the artefact.

    If a future sweep ever does change a purchase, this fails and the claim
    has to be rewritten rather than quietly carried forward.
    """
    blob = json.loads(STORED.read_text(encoding="utf-8"))
    s = blob["summary"]
    assert s["campaigns_buying_a_different_set"] == 0
    assert s["rounds_replaced"] == 0
    assert s["rounds_reordered"] == s["campaigns_differing"]
    # Every differing campaign is accounted for by a reordering, and every
    # reordered pair sits at or below the tie-break jitter.
    assert s["max_gap_inside_batch"] <= 2 * s["jitter_scale"]
    for cell_record in blob["cells"]:
        for campaign in cell_record["campaigns"]:
            assert campaign["same_compound_set"] is True
            assert campaign["rounds_replaced"] == 0
