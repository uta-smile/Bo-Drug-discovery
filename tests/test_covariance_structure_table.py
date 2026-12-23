"""The flexible-covariance generator, and the three ways it could mislead.

``scripts/covariance_structure_table.py`` answers a reviewer who asked whether
the result survives a more flexible task covariance. It does, slightly
reduced, and the arm that relaxes the covariance loses to the arm that does
not in every cell. That shape is easy to report wrongly in three specific
ways, and the tests below are mostly about those rather than about arithmetic.

FIRST, the floor. A two-sided signed-rank test on n families cannot return
below ``2/2**n``. A unanimous six-family result therefore lands exactly on
0.03125 and Holm over two confirmatory contrasts doubles it past 0.05. If the
emitted floor ever stopped tracking the emitted family count, the prose would
quote a p-value as evidence while the design could not supply it.

SECOND, the reference contrast. The published multitask gain is reproduced
here so the two new contrasts are read against it in one sweep. It is not a
third hypothesis and must not enter the Holm adjustment; if it ever did, the
adjustment would spend alpha on a result that is not in question and both new
contrasts would look weaker than the design makes them.

THIRD, the sign. The grid offers negative correlations but the ascent chooses.
Those are different facts, and only the second licenses the word "signed". The
campaign artefacts cannot settle it, because no fitted covariance reaches
them; a separate replay does. So the macro that answers it must be derived
from the replay's own counts and must never be emitted when the replay is
absent, which is the state this generator runs in most often.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "covariance_structure_table",
    ROOT / "scripts" / "covariance_structure_table.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

SOURCE = (ROOT / "scripts" / "covariance_structure_table.py").read_text(
    encoding="utf-8")
MACROS = ROOT / "report" / "generated" / "macros_covariance.tex"
TABLE = ROOT / "report" / "generated" / "table_covariance_structure.tex"

PLAN = {"fone": [10, 20], "ftwo": [10, 20], "fthree": [10, 20]}

GAINS = {"fone": (6.0, 5.0), "ftwo": (5.0, 3.0), "fthree": (4.0, 1.0)}
"""Per family ``(shared gain, flexible gain)`` over the baseline, in points.

Chosen so that no two families share a value on any of the three contrasts.
That is not decoration: ``summarize`` falls back from the exact signed-rank
test to a normal approximation as soon as the vector has ties, and the
approximation can return a p below the exact test's floor. A fixture built
from one repeated number would therefore exercise a different test from the
one the real data uses, and the floor assertions would be meaningless.

The means still come out round -- shared 5.0, flexible 3.0, difference -2.0 --
so a test can state what it expects without arithmetic.
"""


def live_state():
    """``(analysis, plan, n_cells, n_expected)`` for whatever is on disk."""
    cells = gen.covariance_cells(gen.load(gen.RESULTS).get(gen.ACQUISITION, {}))
    if not cells:
        return None
    plan, _ = gen.expected_cells()
    n_expected = sum(len(b) for b in plan.values()) if plan else len(cells)
    return gen.analyse(cells, plan), plan, len(cells), n_expected


def require_complete_sweep():
    """Skip unless the live sweep has landed in full.

    While it has not, the generator withholds every result macro on purpose,
    so a test asserting what the macro file contains would be asserting the
    absence it is designed to produce. The gate itself is tested below on
    fixtures, where completeness is something the test controls.
    """
    state = live_state()
    if state is None:
        pytest.skip("no campaign cells on disk")
    if not gen.sweep_is_complete(*state):
        pytest.skip("sweep incomplete: result macros withheld by design")
    return state


# ---------------------------------------------------------------------------
# the completeness gate: a partial sweep must not reach prose

def test_an_incomplete_sweep_emits_no_result_macro():
    """A true six in a seven-family paper is the hazard. The generator makes
    it a build failure rather than a sentence nobody can check."""
    partial = {k: v for k, v in cells().items() if k != ("fthree", 20)}
    emitted = gen.build_macros(gen.analyse(partial, PLAN), PLAN, "x", 5, 6,
                               None)
    assert not [line for line in emitted
                if line.startswith("\\newcommand")]
    assert any("INCOMPLETE" in line for line in emitted)


def test_a_complete_sweep_emits_the_result_macros():
    """The gate must open, or it is just a broken generator."""
    emitted = gen.build_macros(gen.analyse(cells(), PLAN), PLAN, "x", 6, 6,
                               None)
    declared = [line for line in emitted if line.startswith("\\newcommand")]
    assert declared
    assert any("covFamilies" in line for line in declared)


def test_a_sweep_missing_a_whole_family_is_incomplete():
    """Completeness is measured against the driver's plan, not against what
    happens to be on disk; otherwise a sweep is always complete."""
    short = {k: v for k, v in cells().items() if k[0] != "fthree"}
    analysis = gen.analyse(short, PLAN)
    assert not gen.sweep_is_complete(analysis, PLAN, 4, 6)


def test_an_unreadable_driver_counts_as_incomplete():
    """No plan means completeness cannot be established. The safe reading is
    that it has not been, so the macros stay withheld."""
    analysis = gen.analyse(cells(), PLAN)
    assert not gen.sweep_is_complete(analysis, {}, 6, 6)


def test_an_incomplete_sweep_makes_the_table_refuse_to_render():
    """The table is \\input separately, so gating only the macros would leave
    a partial table renderable on its own."""
    partial = gen.analyse({k: v for k, v in cells().items()
                           if k != ("fthree", 20)}, PLAN)
    rows = gen.build_rows(partial, 6, 5, complete=False)
    assert any(r.startswith("\\covSweepIncompleteRefusingToRender")
               for r in rows)
    assert all(not r.startswith("\\covSweepIncomplete")
               for r in gen.build_rows(gen.analyse(cells(), PLAN), 6, 6,
                                       complete=True))


def macros_of(path):
    """Only letters-only names match, which is the point: an illegal name
    does not come back as a wrong value, it vanishes from this dict."""
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}",
                           path.read_text(encoding="utf-8")))


def on_grid(mean_recall, n, k=10):
    """``n`` campaign recalls on the 1/k grid whose mean is exactly asked for.

    Recall is the share of the true top-k a campaign bought, so every value a
    real run can report is a multiple of 1/k. A fixture of constant off-grid
    values is a cell no campaign could have written, and that is what let an
    exact tie read as a small negative with no test objecting.
    """
    total = mean_recall * k * n
    if abs(total - round(total)) > 1e-9:
        raise ValueError(f"a mean recall of {mean_recall} is unreachable on a "
                         f"1/{k} grid with {n} campaigns")
    high, low = divmod(round(total), n)
    return [(high + 1) / k] * low + [high / k] * (n - low)


def artefact(family, budget, *, shared=5.0, free=3.0, base=0.40, repeats=10,
             history=50, arms=("stl", "mt", "mt_free")):
    """A cell carrying only the fields this generator reads.

    ``shared`` and ``free`` are gains over the baseline in recall POINTS, so a
    test can state the contrast it expects without converting. Ten repeats
    over two targets gives twenty campaigns, which is the smallest count that
    puts every gain these tests use on the grid.
    """
    n = 2 * repeats
    recall = {"stl": base, "mt": base + shared / 100.0,
              "mt_free": base + free / 100.0}
    return {
        "family": family, "budget": budget, "acquisition": "ei",
        "repeats": repeats, "batch": 10, "k": 10, "history": history,
        "history_cluster": 0.0, "history_excludes_top": False,
        "n_pool": 100, "per_target": {"A": {}, "B": {}},
        "arms": {a: {"recall": on_grid(recall[a], n), "auc": [1.0] * n,
                     "recall_mean": recall[a]} for a in arms},
    }


def cells(**overrides):
    """One complete three-family sweep, before any override is applied."""
    out = {}
    for family, budgets in PLAN.items():
        shared, free = GAINS[family]
        for budget in budgets:
            out[(family, budget)] = artefact(family, budget, shared=shared,
                                             free=free)
    out.update(overrides)
    return out


# ---------------------------------------------------------------------------
# the contrasts, and which of them are confirmatory

def test_the_reference_contrast_is_not_adjusted_with_the_new_ones():
    """The published gain is reproduced, not retested. Letting it into Holm
    would divide alpha three ways and weaken both contrasts under question."""
    assert gen.CONFIRMATORY == ("freeMinusStl", "freeMinusMt")
    assert "sharedMinusStl" not in gen.CONFIRMATORY
    result = gen.analyse(cells(), PLAN)
    assert "p_holm" not in result["contrasts"]["sharedMinusStl"]
    for key in gen.CONFIRMATORY:
        assert "p_holm" in result["contrasts"][key]


def test_holm_matches_the_house_implementation():
    """Four copies of these six lines now exist, one beside each set of
    numbers it adjusts. They must not disagree."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from family_inference_audit import holm as house

    for raw in ({"a": 0.03125, "b": 0.0625},
                {"a": 0.5, "b": 0.5, "c": 0.01},
                {"a": 1.0, "b": 0.9}):
        assert gen.holm(raw) == house(raw)


def test_contrasts_are_differences_of_the_arms_they_name():
    result = gen.analyse(cells(), PLAN)["contrasts"]
    assert result["sharedMinusStl"]["mean"] == pytest.approx(5.0)
    assert result["freeMinusStl"]["mean"] == pytest.approx(3.0)
    assert result["freeMinusMt"]["mean"] == pytest.approx(-2.0)


def test_unpaired_arms_are_refused_rather_than_broadcast():
    """Numpy would happily subtract a length-4 vector from a length-8 one by
    broadcasting or raise far from the cause. Either way the result would not
    be the paired difference the design is built on."""
    art = artefact("fone", 10)
    art["arms"]["mt_free"]["recall"] = art["arms"]["mt_free"]["recall"][:1]
    with pytest.raises(ValueError, match="not paired"):
        gen.recall_points(art, "mt_free", "stl")


# ---------------------------------------------------------------------------
# which cells are even eligible

def test_a_cell_without_the_flexible_arm_is_skipped_not_failed():
    """The same driver writes cells for a different stage that carry only two
    arms. Those are finished runs, not broken ones."""
    partial = artefact("ffour", 10, arms=("stl", "mt"))
    chosen = gen.covariance_cells({**cells(), ("ffour", 10): partial})
    assert ("ffour", 10) not in chosen
    assert len(chosen) == len(cells())


def test_a_family_holding_one_of_two_budgets_does_not_enter_the_vector():
    """Half a family averaged beside whole ones would put two different units
    of inference in one vector with nothing saying so."""
    partial = {k: v for k, v in cells().items()
               if k != ("fthree", 20)}
    result = gen.analyse(partial, PLAN)
    assert "fthree" not in result["families"]
    assert result["n_families"] == 2


def test_cells_of_one_family_that_disagree_on_protocol_are_reported():
    bad = cells()
    bad[("fone", 20)] = artefact("fone", 20, history=20)
    assert any("fone" in c for c in gen.check_protocol(bad))
    assert gen.check_protocol(cells()) == []


# ---------------------------------------------------------------------------
# the floor, which is a property of n and not of the data

def test_the_emitted_floor_matches_the_emitted_family_count():
    require_complete_sweep()
    macros = macros_of(MACROS)
    n = int(macros["covFamilies"])
    assert float(macros["covFloor"]) == pytest.approx(2 / 2 ** n, abs=5e-7)


def test_the_holm_floor_is_the_floor_times_the_contrasts_adjusted():
    require_complete_sweep()
    macros = macros_of(MACROS)
    floor, over = float(macros["covFloor"]), int(macros["covHolmOver"])
    assert over == len(gen.CONFIRMATORY)
    assert float(macros["covHolmFloor"]) == pytest.approx(over * floor,
                                                          abs=5e-7)


def test_whether_holm_can_clear_is_stated_and_not_left_to_the_reader():
    """A unanimous result sitting exactly on a floor that Holm pushes past
    0.05 is the live case. The macro must say which side it lands on, and say
    what put it there."""
    require_complete_sweep()
    macros = macros_of(MACROS)
    statement = macros["covHolmFloorStatement"]
    clears = float(macros["covHolmFloor"]) < 0.05
    assert ("a contrast can fall below 0.05" in statement) is clears
    assert ("no contrast reaches 0.05" in statement) is not clears
    assert macros["covHolmFloor"] in statement
    assert macros["covFamiliesWord"] in statement
    assert macros["covHolmOverWord"] in statement


def test_no_macro_states_a_bare_verdict_on_significance():
    """A yes-or-no computed from the family count alone flips the day a
    family lands, with no new observation behind it, and every sentence
    resting on the bare word reverses with it."""
    require_complete_sweep()
    for name, body in macros_of(MACROS).items():
        assert body.strip().lower() not in {"yes", "no", "true", "false"}, name


@pytest.mark.parametrize("n, floor, adjusted, clears", [
    (6, 0.03125, "0.0625", False),
    (7, 0.015625, "0.03125", True),
])
def test_the_floor_statement_states_its_price_on_both_sides(
        n, floor, adjusted, clears):
    """The count and the floor appear whichever way the verdict falls, so the
    sentence cannot gain significance silently when the sweep gains a family.

    Six families and seven are the two states this sweep passes through, and
    the Holm divisor is read from the generator rather than typed, so adding
    a confirmatory contrast cannot leave this testing arithmetic the sweep no
    longer does.
    """
    over = len(gen.CONFIRMATORY)
    assert over == 2, "the expected adjusted floors below assume two"
    statement = gen.holm_floor_statement(n, over, floor)
    assert gen.count_word(n) in statement
    assert adjusted in statement
    assert "two contrasts" in statement
    # Checked both ways: a wording whose two forms shared a substring would
    # let a one-sided test read the negative case as the positive one.
    assert ("a contrast can fall below 0.05" in statement) is clears
    assert ("no contrast reaches 0.05" in statement) is not clears


def test_the_floor_statement_never_reads_as_a_measurement():
    """It is arithmetic on the family count. Wording it as a finding would
    invite a reader to treat the sweep's size as evidence."""
    for n in (5, 6, 7, 8):
        statement = gen.holm_floor_statement(
            n, len(gen.CONFIRMATORY), 2.0 ** (1 - n))
        lowered = statement.lower()
        for forbidden in ("significant", "we find", "shows", "demonstrates",
                          "confirms"):
            assert forbidden not in lowered, (n, forbidden)


def test_no_contrast_reports_a_p_below_its_own_floor():
    """The floor binds the EXACT test. A vector with ties falls back to a
    normal approximation that can slip under it, so this asserts which test
    ran as well as what it returned -- otherwise a fixture that quietly
    switched methods would pass while measuring nothing."""
    result = gen.analyse(cells(), PLAN)
    floor = 2.0 ** (1 - result["n_families"])
    for key, c in result["contrasts"].items():
        assert c["p_method"] == "exact", f"{key} did not use the exact test"
        assert c["p"] >= floor - 1e-12, key


# ---------------------------------------------------------------------------
# provenance: nothing about the families is typed into the script

def test_the_script_names_no_protein_family():
    for family in ("cathepsin", "cyp", "dpp", "hdac", "jak", "mmp", "pi3k"):
        assert family not in SOURCE.lower(), f"{family} is named in the script"


def test_the_script_hard_codes_no_family_count():
    body = "\n".join(line for line in SOURCE.splitlines()
                     if not line.strip().startswith("#"))
    for literal in (" == 6", " == 7", "range(6)", "range(7)"):
        assert literal not in body, f"{literal!r} is typed into the script"


def test_the_script_hard_codes_no_cell_count():
    """"12 of 14" would keep rendering after the driver's cell list moved."""
    body = "\n".join(line for line in SOURCE.splitlines()
                     if not line.strip().startswith("#"))
    for literal in ("= 12", "= 14", "== 12", "== 14"):
        assert literal not in body, f"{literal!r} is typed into the script"


# ---------------------------------------------------------------------------
# the macro file

def test_every_emitted_macro_name_is_a_legal_control_sequence():
    require_complete_sweep()
    declared = re.findall(r"\\newcommand\{\\([^}]+)\}",
                          MACROS.read_text(encoding="utf-8"))
    assert declared, "the macro file declares nothing"
    illegal = [n for n in declared if not n.isalpha()]
    assert illegal == [], f"TeX takes letters only: {illegal}"


def test_macro_names_are_unique_and_carry_a_subsection_prefix():
    require_complete_sweep()
    declared = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}",
                          MACROS.read_text(encoding="utf-8"))
    assert len(declared) == len(set(declared))
    assert all(n.startswith("cov") for n in declared)


def test_the_two_survival_counts_partition_the_families():
    """The block must not be readable as "the gain did not survive". The
    count that kept it and the count that lost it have to add up to n."""
    require_complete_sweep()
    macros = macros_of(MACROS)
    n = int(macros["covFamilies"])
    assert (int(macros["covFreeKeepsGain"])
            + int(macros["covFreeLosesGain"])) == n
    assert int(macros["covFreeMinusStlPositive"]) == int(
        macros["covFreeKeepsGain"])


def test_every_contrast_macro_carries_its_own_n():
    require_complete_sweep()
    macros = macros_of(MACROS)
    for stem in ("covSharedMinusStl", "covFreeMinusStl", "covFreeMinusMt"):
        assert macros[stem + "N"] == macros["covFamilies"]


# ---------------------------------------------------------------------------
# the sign audit, which is a separate artefact and usually absent

def test_sign_macros_are_absent_when_the_replay_has_not_been_produced():
    """The usual state. A generator that emitted a default here would put a
    number behind the word "signed" that nothing measured."""
    emitted = gen.build_macros(gen.analyse(cells(), PLAN), PLAN, "x", 6, 6,
                               None)
    assert not [line for line in emitted if "covSign" in line]


def test_the_signed_claim_follows_the_counted_fits(tmp_path):
    """``covSignAnyNegative`` is the macro a sentence claiming the sign
    restriction was lifted would rest on. It must be derived, never asserted."""
    path = tmp_path / "sign.json"
    for negatives, expected in ((0, "no"), (3, "yes")):
        path.write_text(json.dumps({
            "n_fits": 100, "fits_with_negative_entry": negatives,
            "fraction_fits_with_negative_entry": negatives / 100,
            "negative_pair_entries": negatives, "total_pair_entries": 600,
            "fraction_pair_entries_negative": negatives / 600,
            "min_off_diagonal": -0.3 if negatives else 0.0,
            "negative_candidates_offered": [-0.6, -0.3],
            "repeats_per_family": 32, "n_families": 2,
            "per_family": [
                {"family": "fone", "n_fits": 50,
                 "fraction_fits_with_negative_entry": negatives / 100},
                {"family": "ftwo", "n_fits": 50,
                 "fraction_fits_with_negative_entry": 0.0}]}),
            encoding="utf-8")
        emitted = "\n".join(gen.build_macros(
            gen.analyse(cells(), PLAN), PLAN, "x", 6, 6,
            gen.load_sign_audit(path)))
        assert f"\\newcommand{{\\covSignAnyNegative}}{{{expected}}}" in emitted


def test_an_absent_replay_file_reads_as_absent_rather_than_raising(tmp_path):
    assert gen.load_sign_audit(tmp_path / "nothing.json") is None


# ---------------------------------------------------------------------------
# the table

def test_table_is_a_single_well_formed_tabular():
    text = TABLE.read_text(encoding="utf-8")
    assert text.count(r"\begin{tabular}") == text.count(r"\end{tabular}") == 1
    cols = len(re.search(r"\\begin\{tabular\}\{([a-z|]+)\}", text).group(1))
    for line in text.splitlines():
        if line.startswith("%") or "&" not in line:
            continue
        assert line.rstrip().endswith("\\\\"), f"row lost its break: {line}"
        if "multicolumn" not in line:
            assert line.count("&") + 1 == cols, f"wrong width: {line}"


def test_table_carries_its_generator_and_no_float_of_its_own():
    text = TABLE.read_text(encoding="utf-8")
    assert text.startswith(
        "% Generated by scripts/covariance_structure_table.py")
    for owned_by_the_manuscript in (r"\begin{table}", r"\caption", r"\label"):
        assert owned_by_the_manuscript not in text


def test_table_has_a_column_for_every_configured_contrast():
    text = TABLE.read_text(encoding="utf-8")
    for spec in gen.CONTRASTS:
        assert spec["label"] in text


def test_table_has_a_row_for_every_complete_family():
    """Read from the artefacts, so a seventh family's arrival adds a row
    without anything here being edited."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from family_inference_audit import family_label

    live = gen.covariance_cells(gen.load(gen.RESULTS).get(gen.ACQUISITION, {}))
    if not live:
        pytest.skip("no campaign cells on disk")
    plan, _ = gen.expected_cells()
    text = TABLE.read_text(encoding="utf-8")
    for family in gen.analyse(live, plan)["families"]:
        assert f"{family_label(family)} &" in text


def test_the_live_table_and_macros_agree_on_the_family_count():
    """Two files written by one run. A mismatch means one of them is stale."""
    analysis, _plan, _n, _expected = require_complete_sweep()
    assert int(macros_of(MACROS)["covFamilies"]) == analysis["n_families"]


# ---------------------------------------------------------------------------
# the proposed wording, against the macros that back it

PROSE = ROOT / "scripts" / "covariance_PROSE.tex"


def test_every_macro_the_prose_uses_is_one_the_generator_emits():
    """The house rule is that no number reaches the manuscript without a
    generator behind it. A macro used in the draft and never emitted is that
    rule failing in the direction nobody notices: TeX stops with an undefined
    control sequence only once somebody pastes the block in.

    The sign macros are the deliberate exception. They come from a separate,
    slower replay and are absent until it has been produced, so when it has
    not been, those and only those may be missing.
    """
    require_complete_sweep()
    used = set(re.findall(r"\\(cov[A-Za-z]+)\{\}",
                          PROSE.read_text(encoding="utf-8")))
    assert used, "the draft cites no macros"
    emitted = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}",
                             MACROS.read_text(encoding="utf-8")))
    missing = used - emitted
    if gen.load_sign_audit() is None:
        assert all(n.startswith("covSign") for n in missing), missing
    else:
        assert missing == set(), missing


def test_the_prose_names_no_bare_number_outside_a_macro():
    """Digits in the draft must be structural (a block number, a section
    number, a threshold being quoted) and never a measurement. A measured
    value typed in by hand is exactly the drift the generators exist to stop.
    """
    body = [line for line in PROSE.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("%")]
    # Strip macro calls and the section pointers before looking for digits.
    text = re.sub(r"\\cov[A-Za-z]+\{\}", "", "\n".join(body))
    text = re.sub(r"S8\.\d|\$0\.05\$|\\covHolmOver", "", text)
    assert not re.search(r"\d+\.\d+", text), (
        "a decimal number is typed into the draft: "
        f"{re.findall(r'[^ ]*\d+\.\d+[^ ]*', text)}")


def test_a_selection_at_the_edge_of_its_grid_is_flagged_as_a_wall(tmp_path):
    """``src/molbo/surrogate.py`` documents why this matters for the shared
    coupling: a value selected at the edge of its own grid is a wall, not an
    estimate. The same standard has to apply to the negative end, or the
    draft would report the extent of a negative coupling that the grid, not
    the data, chose."""
    path = tmp_path / "sign.json"

    def written(minimum):
        path.write_text(json.dumps({
            "n_fits": 10, "fits_with_negative_entry": 1,
            "fraction_fits_with_negative_entry": 0.1,
            "negative_pair_entries": 1, "total_pair_entries": 60,
            "fraction_pair_entries_negative": 1 / 60,
            "min_off_diagonal": minimum,
            "negative_candidates_offered": [-0.6, -0.3],
            "repeats_per_family": 32, "n_families": 1,
            "per_family": [{"family": "fone", "n_fits": 10,
                            "fraction_fits_with_negative_entry": 0.1}]}),
            encoding="utf-8")
        return "\n".join(gen.build_macros(gen.analyse(cells(), PLAN), PLAN,
                                          "x", 6, 6, gen.load_sign_audit(path)))

    # The ascent went as negative as it was allowed to: not identified.
    assert r"\newcommand{\covSignAtGridEdge}{yes}" in written(-0.6)
    # It stopped short of the edge, so the value is interior and informative.
    assert r"\newcommand{\covSignAtGridEdge}{no}" in written(-0.3)


# ---------------------------------------------------------------------------
# the association between taking a negative entry and what it cost

def sign_json(rates, *, offered=(-0.6, -0.3), minimum=-0.6):
    """A replay summary carrying a per-family negative-selection rate."""
    total = sum(rates.values())
    return {
        "n_fits": 100 * len(rates),
        "fits_with_negative_entry": int(100 * total),
        "fraction_fits_with_negative_entry": total / max(len(rates), 1),
        "negative_pair_entries": int(100 * total), "total_pair_entries": 600,
        "fraction_pair_entries_negative": 0.05,
        "min_off_diagonal": minimum,
        "negative_candidates_offered": list(offered),
        "repeats_per_family": 32, "n_families": len(rates),
        "per_family": [{"family": f, "n_fits": 100,
                        "fraction_fits_with_negative_entry": r}
                       for f, r in rates.items()],
    }


def test_both_correlations_are_emitted_not_just_the_stronger():
    """Reporting the better of two after seeing both is the behaviour this
    paper criticises. The weaker one is emitted precisely because a reader
    who sees only the strong one cannot tell a second was computed."""
    assoc = gen.association(
        gen.analyse(cells(), PLAN),
        sign_json({"fone": 0.6, "ftwo": 0.3, "fthree": 0.05}))
    assert set(assoc["contrasts"]) == set(gen.ASSOCIATION_CONTRASTS)
    emitted = "\n".join(gen.build_macros(gen.analyse(cells(), PLAN), PLAN,
                                         "x", 6, 6, None, assoc))
    for stem in ("covAssocGainRho", "covAssocGainP",
                 "covAssocCostRho", "covAssocCostP", "covAssocN"):
        assert f"\\newcommand{{\\{stem}}}" in emitted


def test_the_stronger_correlation_is_reported_first():
    """Order is load bearing: the draft reads them in this order and the
    weaker is introduced as the weaker."""
    assert gen.ASSOCIATION_CONTRASTS[0] == "freeMinusStl"
    assert gen.ASSOCIATION_CONTRASTS[1] == "freeMinusMt"


def test_the_association_is_withheld_when_the_replay_misses_a_family():
    """A correlation over five families quoted in a six-family sentence is
    the partial-sweep defect one level down."""
    analysis = gen.analyse(cells(), PLAN)
    assert gen.association(analysis, sign_json({"fone": 0.6, "ftwo": 0.3})) is None
    assert gen.association(analysis, None) is None


def test_the_association_is_withheld_when_the_replay_has_a_stranger():
    """A family in the replay that the campaign analysis does not hold means
    the two artefacts describe different sweeps."""
    analysis = gen.analyse(cells(), PLAN)
    extra = sign_json({"fone": 0.6, "ftwo": 0.3, "fthree": 0.05,
                       "fstranger": 0.1})
    assert gen.association(analysis, extra) is None


def test_the_association_recovers_a_direction_it_is_given():
    """A rate that falls as the gain rises must come back negative, or the
    sentence built on it would point the wrong way."""
    analysis = gen.analyse(cells(), PLAN)
    # GAINS gives fone the largest flexible gain and fthree the smallest.
    falling = gen.association(
        analysis, sign_json({"fone": 0.05, "ftwo": 0.3, "fthree": 0.6}))
    assert falling["contrasts"]["freeMinusStl"]["rho"] < 0
    rising = gen.association(
        analysis, sign_json({"fone": 0.6, "ftwo": 0.3, "fthree": 0.05}))
    assert rising["contrasts"]["freeMinusStl"]["rho"] > 0


def test_the_live_association_covers_the_live_families():
    """Guards the real pair of artefacts against drifting apart."""
    state = live_state()
    if state is None or gen.load_sign_audit() is None:
        pytest.skip("campaign cells or replay absent")
    analysis = state[0]
    assoc = gen.association(analysis, gen.load_sign_audit())
    if assoc is None:
        pytest.skip("replay does not cover the analysed families")
    assert assoc["n"] == analysis["n_families"]


# ---------------------------------------------------------------------------
# the quarantine, which exists to stop a rejected draft being applied

def test_the_quarantine_holds_nothing_that_can_be_pasted():
    """Withdrawn wording is kept for the record, not for use. Everything
    after the quarantine marker must be commented, so that a block which was
    examined and rejected cannot be lifted out of this file by someone
    skimming it for text that looks like prose."""
    text = PROSE.read_text(encoding="utf-8")
    assert "QUARANTINE" in text, "the quarantine marker is gone"
    tail = text.split("QUARANTINE", 1)[1]
    live = [line for line in tail.splitlines()
            if line.strip() and not line.lstrip().startswith("%")]
    assert live == [], f"applicable text inside the quarantine: {live}"


def test_the_withdrawn_block_is_not_offered_as_a_block():
    """It keeps its number so that earlier instructions naming BLOCK 4 and
    BLOCK 5 still point where they did, but it must not read as available."""
    text = PROSE.read_text(encoding="utf-8")
    index = text.split("% ====", 1)[0]
    assert re.search(r"BLOCK 3\s+WITHDRAWN", index), (
        "the block index does not mark BLOCK 3 withdrawn")
    for other in ("BLOCK 4", "BLOCK 5"):
        assert other in text, f"{other} was renumbered; references will rot"


def test_the_draft_does_not_claim_the_flexible_arm_survives():
    """Three readers reached for "survives" independently, and it asserts the
    one thing the data do not license: the flexible arm's gain over the
    single-task baseline has an interval that includes zero. The demonstrated
    comparison is against the SHARED arm, whose interval is clear of zero.
    Guarded in the applicable text only -- the header and the quarantine
    discuss the word on purpose."""
    live = [line for line in PROSE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("%")]
    offenders = [line for line in live
                 if re.search(r"\bsurviv", line, re.IGNORECASE)]
    assert offenders == [], offenders


def test_the_weaker_contrast_is_never_quoted_without_its_interval():
    """``mt_free - stl`` is the contrast a compression overstates. Wherever
    the draft gives its value it must give the interval in the same block, or
    a reader sees a positive number with nothing saying it spans zero."""
    text = PROSE.read_text(encoding="utf-8")
    blocks = re.split(r"^% =+ BLOCK ", text, flags=re.MULTILINE)
    for block in blocks:
        live = "\n".join(line for line in block.splitlines()
                         if line.strip() and not line.lstrip().startswith("%"))
        if r"\covFreeMinusStl{}" in live:
            assert r"\covFreeMinusStlCi{}" in live, (
                "a block quotes the flexible arm's gain without its interval")


# ---------------------------------------------------------------------------
# an exact tie is a tie, not a very small loss

JAK_B200 = ROOT / "results" / "generality" / "gen_ei_jak_b200.json"


def test_a_tie_is_exactly_zero_however_the_campaigns_are_ordered():
    """Recall sits on a 1/k grid, so two arms holding the same multiset of
    outcomes tie exactly. Read as floats their difference need not sum to
    zero, and whatever residue survives carries a sign."""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 11, size=128) / 10.0
    art = artefact("fone", 10)
    art["arms"]["mt"]["recall"] = [float(v) for v in base]
    art["arms"]["mt_free"]["recall"] = [float(v) for v in rng.permutation(base)]
    assert float(gen.recall_points(art, "mt_free", "mt").mean()) == 0.0


@pytest.mark.skipif(not JAK_B200.exists(), reason="jak b200 has not landed")
def test_the_live_tie_would_have_been_counted_as_a_loss_by_the_float_path():
    """The cell this guard exists for. Keeping the naive computation beside
    the corrected one means the test fails if the fix is ever reverted,
    rather than passing because the data changed."""
    art = json.loads(JAK_B200.read_text())
    x = np.asarray(art["arms"]["mt_free"]["recall"], dtype=float)
    y = np.asarray(art["arms"]["mt"]["recall"], dtype=float)
    naive = float(((x - y) * 100.0).mean())
    assert naive != 0.0 and naive < 0.0
    assert float(gen.recall_points(art, "mt_free", "mt").mean()) == 0.0


def test_a_cell_without_a_recorded_k_is_refused():
    """Without k the grid is unknown, and snapping to a guessed one would
    turn a real difference into a tie."""
    art = artefact("fone", 10)
    del art["k"]
    with pytest.raises(ValueError, match="no k recorded"):
        gen.recall_points(art, "mt_free", "mt")


def test_recall_off_the_grid_is_refused_rather_than_rounded():
    art = artefact("fone", 10)
    art["arms"]["mt_free"]["recall"] = [0.4137] * len(
        art["arms"]["mt_free"]["recall"])
    with pytest.raises(ValueError, match="off the 1/10 grid"):
        gen.recall_points(art, "mt_free", "mt")


@pytest.mark.parametrize("pos, neg, zero, total, must_hold, must_not", [
    (0, 12, 1, 13, "is an exact tie", "all "),
    (0, 13, 0, 13, "all thirteen are negative", "tie"),
    (6, 0, 0, 6, "all six are positive", "tie"),
    (0, 4, 2, 6, "are exact ties", "all "),
    (3, 2, 1, 6, "is an exact tie", "all "),
])
def test_the_split_names_ties_and_never_rounds_them_away(
        pos, neg, zero, total, must_hold, must_not):
    """"None positive" invites the reader to subtract and call the rest
    negative. Where a tie exists that subtraction is wrong, so the wording
    has to carry it."""
    split = gen.sign_split(pos, neg, zero, total)
    assert must_hold in split
    assert must_not not in split


def test_no_split_claims_all_when_a_tie_exists():
    for pos in range(0, 4):
        for zero in range(1, 4):
            neg = 6 - pos - zero
            if neg < 0:
                continue
            assert "all " not in gen.sign_split(pos, neg, zero, 6)


def test_the_counted_cells_are_the_cells_the_family_test_saw():
    """A family holding one of its two budgets shifts its own mean, so it
    enters neither the statistics nor the cell counts. Counting it in one
    and not the other would let prose quote a cell total no test used."""
    partial = cells()
    del partial[("fthree", 20)]
    result = gen.analyse(partial, PLAN)
    assert "fthree" not in result["families"]
    for key, c in result["contrasts"].items():
        assert all(not name.startswith("fthree") for name in c["per_cell"]), key
        assert c["n_cells"] == 2 * len(result["families"]), key


def test_every_contrast_counts_each_value_exactly_once():
    result = gen.analyse(cells(), PLAN)
    for key, c in result["contrasts"].items():
        assert c["positive"] + c["negative"] + c["zero"] == c["n"], key
        assert (c["cells_positive"] + c["cells_negative"]
                + c["cells_zero"] == c["n_cells"]), key


# ---------------------------------------------------------------------------
# wording the family count must not be able to flip

def live_prose():
    """The prose a document would receive, comments and quarantine removed."""
    out, quarantined = [], False
    for line in PROSE.read_text(encoding="utf-8").splitlines():
        if "WITHDRAWN DRAFTS" in line:
            quarantined = True
        if quarantined or not line.strip() or line.lstrip().startswith("%"):
            continue
        out.append(line)
    return "\n".join(out)


@pytest.mark.parametrize("phrase", [
    "cannot clear",
    "however large the effect",
    "is unanimous",
    "in any family or any cell",
    "lands exactly on that floor",
])
def test_the_prose_asserts_no_verdict_the_family_count_can_flip(phrase):
    """Each of these was true at six families and false or unsupported at
    seven. A sentence that reverses when a scheduled cell lands rewrites its
    own truth value with no new observation behind it, so the conclusion has
    to arrive through a macro that carries what bought it."""
    assert phrase not in live_prose(), phrase


def test_the_prose_counts_signs_through_macros_rather_than_in_words():
    """Spelling a count into the prose fixes it at the sweep's current size.
    The split macros restate themselves when a family lands."""
    text = live_prose()
    for stem in ("covFreeMinusMtSplit", "covFreeMinusMtCellSplit",
                 "covHolmFloorStatement"):
        assert stem in text, stem


def test_the_prose_names_which_test_produced_its_p():
    """A tie sends `summarize` to the normal approximation, whose p is not
    bounded by the exact floor quoted beside it. The reader must not have to
    assume which ran."""
    text = live_prose()
    assert "covFreeMinusMtPMethod" in text


def test_the_interval_claim_matches_the_measured_interval():
    """The prose says the shared arm's interval is clear of zero. If a
    regeneration ever moves that bound across zero, the sentence becomes
    false while every macro in it still resolves."""
    require_complete_sweep()
    text = live_prose()
    if "interval clear of" not in text:
        pytest.skip("the claim is not made")
    macros = macros_of(MACROS)
    low = float(re.findall(r"[-+]?\d*\.?\d+", macros["covSharedMinusStlCi"])[0])
    assert low > 0, "the interval is not clear of zero but the prose says it is"
