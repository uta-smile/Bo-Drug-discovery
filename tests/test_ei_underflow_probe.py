"""The underflow probe must stay the campaign it claims to be instrumenting.

``scripts/ei_underflow_probe.py`` answers Reviewer 3's numerical objection by
counting, inside the selection loop, how often expected improvement evaluates
to exactly zero and whether that ever reached the batch boundary. Every number
it reports is worthless unless the campaigns it traces are the stored ones, and
the only thing that keeps them so is that it mirrors
``dense_block_campaign.main``'s random streams by hand: history from
``default_rng(seed + 1009*r + 97*ti)``, then a fresh generator of the same seed
per arm.

That mirroring is a copy, and a copy drifts. If the campaign driver ever
changes how it seeds a repeat, how it slices the auxiliary history, or in what
order it visits targets, the probe will keep running and keep printing
plausible numbers about campaigns nobody ever ran. So the headline test here
re-runs a real cell and demands an EXACT elementwise match against the stored
artefact. Not a tolerance: zero. A tolerance would pass through precisely the
drift this is meant to catch.

The accounting tests below it are synthetic and instant. They pin the one piece
of arithmetic a reader has to trust, which is when the top-q boundary counts as
having fallen inside a block of tied zeros.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "ei_underflow_probe", ROOT / "scripts" / "ei_underflow_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

# The cheapest real cell in the sweep: 167 compounds, budget 37. It costs a
# few seconds, which is the price of testing the property that matters.
CELL = {"family": "cathepsin", "budget": 37, "history": 20, "repeats": 32}
ARTEFACT = ROOT / "results" / "generality" / "gen_ei_cathepsin_b37.json"


@pytest.fixture(scope="module")
def block():
    """The cathepsin block, or a skip.

    `build_block` needs the 839 MB BindingDB dump only the first time; after
    that the cut block is a cached CSV and the dump can be absent. Testing for
    the dump would therefore skip on every checkout that has the cache, which
    is all of them, and the headline test would never run. Try the load and
    skip only on the SystemExit `build_block` raises when it genuinely cannot
    proceed.
    """
    try:
        return probe.load_block(CELL["family"], probe.SOURCE, 0.02)
    except SystemExit as exc:
        pytest.skip(f"cathepsin block unavailable: {exc}")


def _event(acq, *, selected, eligible=None, mu=None, sd=None, observed=(0,),
           n_observed=10, rnd=0):
    """A selection-round trace event, shaped as ``run_campaign`` emits one."""
    acq = np.asarray(acq, dtype=float)
    eligible = (np.arange(len(acq)) if eligible is None
                else np.asarray(eligible, dtype=np.intp))
    return {"round": rnd, "n_observed": n_observed, "eligible": eligible,
            "observed": np.asarray(observed, dtype=np.intp),
            "mu": np.zeros(len(acq)) if mu is None else np.asarray(mu, float),
            "sd": np.ones(len(acq)) if sd is None else np.asarray(sd, float),
            "acq": acq, "selected": np.asarray(selected, dtype=np.intp)}


def test_initial_design_round_is_not_scored():
    """Before a model runs there is no acquisition surface, and counting that
    round as "no underflow" would dilute every fraction the probe reports."""
    ev = _event([1.0, 2.0], selected=[0])
    ev["acq"] = None
    assert probe.round_record(ev, np.zeros(2), 10, 10, 37) is None


def test_zero_and_positive_counts_come_from_the_surface():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    rec = probe.round_record(
        _event([3.0, 2.0, 0.0, 0.0, 0.0], selected=[0, 1, 2]),
        y, k=2, batch=3, budget=13)
    assert rec["n_pos"] == 2
    assert rec["n_zero"] == 3
    assert rec["n_neg"] == 0
    assert rec["frac_zero"] == pytest.approx(3 / 5)
    assert rec["take"] == 3


def test_boundary_counts_only_when_the_tie_actually_decides():
    """Three cases that look alike and are not.

    The batch takes every strictly positive score first, then fills from the
    tied zeros. The tie decides the batch only when the zeros outnumber the
    slots left for them. Exhausting the zeros exactly is forced, not arbitrary,
    and counting it would overstate how often the jitter chose the compounds.
    """
    y = np.arange(5, dtype=float)
    # Enough positives to fill the batch: the zeros are never reached.
    filled = probe.round_record(
        _event([3.0, 2.0, 1.0, 0.0, 0.0], selected=[0, 1, 2]),
        y, k=2, batch=3, budget=13)
    assert filled["boundary_in_zeros"] is False
    # Two positives, one slot left, exactly one zero: forced, not a choice.
    forced = probe.round_record(
        _event([3.0, 2.0, 0.0], selected=[0, 1, 2], eligible=[0, 1, 2]),
        y, k=2, batch=3, budget=13)
    assert forced["boundary_in_zeros"] is False
    # Two positives, one slot left, three zeros: the jitter picks the third.
    contested = probe.round_record(
        _event([3.0, 2.0, 0.0, 0.0, 0.0], selected=[0, 1, 2]),
        y, k=2, batch=3, budget=13)
    assert contested["boundary_in_zeros"] is True
    assert contested["n_selected_zero"] == 1


def test_selected_scores_are_looked_up_by_identity_not_by_position():
    """`selected` holds library indices and `acq` is indexed by candidate, so
    the two line up only through `eligible`. Reading `acq[selected]` directly
    would silently score the wrong compounds whenever anything is ineligible."""
    rec = probe.round_record(
        _event([0.0, 5.0, 0.0], eligible=[7, 8, 9], selected=[8]),
        np.arange(10, dtype=float), k=2, batch=1, budget=11)
    assert rec["n_selected_zero"] == 0
    bad = _event([0.0, 5.0, 0.0], eligible=[7, 8, 9], selected=[3])
    with pytest.raises(AssertionError):
        probe.round_record(bad, np.arange(10, dtype=float), k=2, batch=1,
                           budget=11)


def test_logei_agreement_is_measured_against_the_same_posterior():
    """A posterior deep in the tail, where EI underflows and logEI does not.

    This is the configuration the whole probe exists to detect, so the
    instrument has to register it rather than report agreement by luck.
    """
    mu = np.array([-40.0, -30.0, -20.0])
    sd = np.array([1.0, 1.0, 1.0])
    acq = probe.np.zeros(3)      # EI has underflowed everywhere
    rec = probe.round_record(
        _event(acq, mu=mu, sd=sd, selected=[0], observed=[0]),
        np.array([0.0, 1.0, 2.0]), k=2, batch=1, budget=11)
    assert rec["n_zero"] == 3
    # logEI still orders them, and prefers the largest mu, which EI's flat
    # surface could not have found.
    assert rec["logei_topq_agrees"] is False


@pytest.mark.skipif(not ARTEFACT.exists(),
                    reason="needs the stored EI cell from 07_generality.sh")
def test_probe_reproduces_a_stored_campaign_exactly(block):
    """The property the probe's credibility rests on.

    Any drift between this script's hand-mirrored streams and the campaign
    driver's own makes every underflow number describe campaigns that were
    never run. An exact match is the only check that catches it, because a
    drifted initial design still produces entirely reasonable-looking output.
    """
    K, vals, targets = block
    per_arm = probe.run_cell(
        K, vals, targets, budget=CELL["budget"], batch=10, n_init=10, k=10,
        history=CELL["history"], repeats=CELL["repeats"], seed=0,
        arms=["stl", "mt"], exclude_top=False)
    result = probe.verify(ARTEFACT, per_arm)
    assert result["max_abs_difference"] == 0.0, (
        "the probe no longer reproduces the stored campaigns; its random "
        "streams have drifted from dense_block_campaign.main")
    assert result["reproduces"] is True
    stored = json.loads(ARTEFACT.read_text(encoding="utf-8"))
    assert len(per_arm["mt"]["auc"]) == len(stored["arms"]["mt"]["auc"])


@pytest.mark.skipif(not ARTEFACT.exists(),
                    reason="needs the stored EI cell from 07_generality.sh")
def test_verify_reports_a_mismatch_rather_than_passing_it():
    """The guard above is only worth having if it can fail. Perturb one value
    and the comparison must notice; otherwise the test is decorative."""
    per_arm = {"stl": {"auc": [0.0], "recall": [0.0]}}
    result = probe.verify(ARTEFACT, per_arm)
    assert result["reproduces"] is False
