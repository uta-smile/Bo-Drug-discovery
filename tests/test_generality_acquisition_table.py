"""The seven-family generality generator, including its partial-sweep rules.

``scripts/generality_acquisition_table.py`` is run while
``experiments/07_generality.sh`` is still computing, so most of its risk is in
what it does with a sweep that has not finished.

Two failures would be invisible in the output. A family holding one of its two
budgets could be averaged anyway and enter the family vector beside families
built from two, so one entry would mean something different from the rest with
nothing in the table saying so. And the expected cell count could be typed in
here, in which case "9 of 14" would keep rendering after the driver's cell list
moved, and would be wrong by exactly the amount nobody checks.

The third risk is specific to ``logei``. It is a strictly increasing function
of EI, so it is expected to reproduce EI exactly, and a signed-rank test on a
vector of exact zeros returns 1.0, which reads as "no evidence of a
difference" when the truth is "no difference". The generator reports a count
instead. But recall and AUC have to be counted separately: a campaign that
bought a different compound mid-run and still finished holding the same top-k
has identical recall and a different AUC, and since the GP fit is the same in
both runs, that AUC gap is the only trace a changed selection leaves.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "generality_acquisition_table",
    ROOT / "scripts" / "generality_acquisition_table.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

PLAN = {"fone": [10, 20], "ftwo": [10, 20], "fthree": [10, 20]}


def artefact(family, budget, acquisition, diff, *, base=0.40, auc_shift=0.0,
             repeats=2, history=50, k=1000):
    # Recall is a hit count over k, so it lives on a 1/k grid, and the
    # generator refuses an artefact off that grid: rounding an off-grid
    # value would invent a tie or destroy one, and a tie is what selects
    # the exact signed-rank test over its normal approximation. These
    # fixtures therefore snap to the grid rather than carrying raw float
    # sums. k is larger than the real sweep's 10 so that a three-decimal
    # diff stays exact; points are diff*100 either way, so no expected
    # number in this file changes.
    n = 2 * repeats
    h_stl, h_mt = round(base * k), round((base + diff) * k)
    r_stl, r_mt = h_stl / k, h_mt / k
    return {
        "family": family, "budget": budget, "acquisition": acquisition,
        "repeats": repeats, "batch": 10, "k": k, "history": history,
        "history_cluster": 0.0, "history_excludes_top": False,
        "n_pool": 100, "per_target": {"A": {}, "B": {}},
        "arms": {
            "stl": {"recall": [r_stl] * n, "auc": [1.0 + auc_shift] * n,
                    "recall_mean": r_stl, "delta_vs_stl": 0.0},
            "mt": {"recall": [r_mt] * n, "auc": [1.0 + diff] * n,
                   "recall_mean": r_mt, "delta_vs_stl": diff},
        },
    }


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    """A partial sweep: EI complete, logEI complete, threshold missing a cell."""
    res = tmp_path / "generality"
    res.mkdir()
    ei = {("fone", 10): 0.10, ("fone", 20): 0.20,
          ("ftwo", 10): 0.30, ("ftwo", 20): 0.10,
          ("fthree", 10): 0.05, ("fthree", 20): 0.15}
    for (fam, b), d in ei.items():
        (res / f"gen_ei_{fam}_b{b}.json").write_text(
            json.dumps(artefact(fam, b, "ei", d)), encoding="utf-8")
        # logEI matches EI on recall everywhere, and on AUC everywhere but one
        # cell, which is the configuration this generator must not flatten.
        shift = 1e-4 if (fam, b) == ("ftwo", 20) else 0.0
        (res / f"gen_logei_{fam}_b{b}.json").write_text(
            json.dumps(artefact(fam, b, "logei", d, auc_shift=shift)),
            encoding="utf-8")
    for (fam, b), d in ei.items():
        if (fam, b) == ("fthree", 20):
            continue                      # the cell still computing
        (res / f"gen_threshold_{fam}_b{b}.json").write_text(
            json.dumps(artefact(fam, b, "threshold", d + 0.04)),
            encoding="utf-8")

    driver = tmp_path / "07_generality.sh"
    driver.write_text(
        '#   REPEATS=2 GEN_CELLS="fone:10" STAGE=covariance bash it\n'
        'GEN_CELLS="${GEN_CELLS:-fone:10 fone:20 ftwo:10 ftwo:20 '
        'fthree:10 fthree:20}"\n', encoding="utf-8")

    monkeypatch.setattr(gen, "RESULTS", res)
    monkeypatch.setattr(gen, "DRIVER", driver)
    monkeypatch.setattr(gen, "OUT_TABLE", tmp_path / "table.tex")
    monkeypatch.setattr(gen, "OUT_MACROS", tmp_path / "macros.tex")
    monkeypatch.setattr(gen, "OUT_JSON", tmp_path / "gen.json")
    # Point the optional divergence audit at a path that does not exist, so a
    # synthetic sweep cannot pick up the repository's real one and emit real
    # numbers into a test's macros.
    monkeypatch.setattr(gen, "DIVERGENCE", tmp_path / "absent.json")
    return tmp_path


def macros_of(path):
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}",
                           path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# the expected cell list is derived, not typed

def test_plan_comes_from_the_real_driver_and_skips_its_usage_comment():
    """`07_generality.sh` shows a one-cell override in a comment a few lines
    above the real default. A looser pattern reads the comment and reports a
    fourteen-cell sweep as a one-cell sweep."""
    plan, source = gen.expected_cells()
    assert source == "07_generality.sh"
    assert len(plan) == 7, "the sweep is a seven-family study"
    assert sum(len(b) for b in plan.values()) == 14
    assert plan["cathepsin"] == [37, 55]
    assert set(plan) >= {"cyp", "dpp", "hdac", "jak", "mmp", "pi3k"}


def test_a_missing_driver_is_reported_rather_than_guessed(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "DRIVER", tmp_path / "absent.sh")
    plan, source = gen.expected_cells()
    assert plan == {}
    assert source == "unavailable"


# ---------------------------------------------------------------------------
# a half-finished family is not a family

def test_a_family_missing_a_budget_is_excluded_from_inference():
    cells = {("fone", 10): 1, ("fone", 20): 1, ("ftwo", 10): 1}
    assert gen.complete_families(cells, PLAN) == ["fone"]


def test_completeness_falls_back_on_observed_budgets_without_a_driver():
    """With no plan to read, the widest budget set seen for a family is the
    best available statement of what complete means."""
    cells = {("fone", 10): 1, ("fone", 20): 1, ("ftwo", 10): 1}
    assert gen.complete_families(cells, {}) == ["fone", "ftwo"]


def test_only_complete_families_reach_the_family_vector():
    cells = {("fone", 10): 10.0, ("fone", 20): 20.0, ("ftwo", 10): 30.0}
    assert gen.to_families(cells, ["fone"]) == {"fone": 15.0}


# ---------------------------------------------------------------------------
# seven families change the arithmetic

def test_the_seven_family_floor_clears_the_conventional_threshold():
    """At six families a unanimous result cannot cross 0.05 after Holm over
    two contrasts; at seven it can. That difference is the whole reason this
    sweep is the primary answer and the six-family scan is the secondary one."""
    six = gen.summarize([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    seven = gen.summarize([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert six["p_floor"] == pytest.approx(2 / 2 ** 6)
    assert seven["p_floor"] == pytest.approx(2 / 2 ** 7) == pytest.approx(0.015625)
    assert 2 * six["p_floor"] > 0.05
    assert 2 * seven["p_floor"] < 0.05


def test_summarize_declines_an_interval_it_cannot_form():
    assert gen.summarize([])["n"] == 0
    assert gen.summarize([3.0])["p"] is None


# ---------------------------------------------------------------------------
# logEI is counted, not tested

def test_identical_cells_separates_recall_from_auc():
    base = {("f", 1): artefact("f", 1, "ei", 0.1)}
    same = {("f", 1): artefact("f", 1, "logei", 0.1)}
    moved = {("f", 1): artefact("f", 1, "logei", 0.1, auc_shift=1e-4)}
    assert gen.identical_cells(same, base)["n_identical_recall"] == 1
    assert gen.identical_cells(same, base)["n_identical_auc"] == 1
    shifted = gen.identical_cells(moved, base)
    assert shifted["n_identical_recall"] == 1, "recall is untouched"
    assert shifted["n_identical_auc"] == 0, "the trace moved and must show"
    assert shifted["cells_with_auc_difference"] == ["f_b1"]
    assert shifted["max_auc_difference"] == pytest.approx(1e-4)


def test_logei_is_reported_as_a_count_and_names_the_divergent_cell(sweep):
    gen.main()
    macros = macros_of(sweep / "macros.tex")
    assert macros["genAcqIdenticalLogei"] == "6/6"
    assert macros["genAcqAucIdenticalLogei"] == "5/6"
    # Rendered through the display-name lookup, like every other family in
    # the table, so one list cannot read in a different style from the rest.
    assert macros["genAcqAucDiffCellsLogei"] == "FTWO $b20$"
    assert macros["genAcqAucDiffCountLogei"] == "1"
    # No p-value is emitted for a difference that is identically zero.
    assert "genAcqVsEiPLogei" not in macros
    assert "genAcqVsEiLogei" not in macros


def test_exact_zero_renders_as_zero_not_as_a_rounded_small_number():
    assert gen.fmt_sci(0.0) == "$0$"
    assert gen.fmt_sci(5.6e-4) == "$5.6\\times 10^{-4}$"


# ---------------------------------------------------------------------------
# end to end on a partial sweep

def test_partial_sweep_reports_its_own_incompleteness(sweep):
    gen.main()
    macros = macros_of(sweep / "macros.tex")
    assert macros["genAcqExpectedCells"] == "6"
    assert macros["genAcqExpectedFamilies"] == "3"
    assert macros["genAcqCellsEi"] == "6/6"
    assert macros["genAcqCellsThreshold"] == "5/6"
    assert macros["genAcqFamiliesEi"] == "3"
    assert macros["genAcqFamiliesThreshold"] == "2"


def test_family_level_numbers_use_only_complete_families(sweep):
    gen.main()
    macros = macros_of(sweep / "macros.tex")
    # EI: fone 15, ftwo 20, fthree 10 -> mean 15.
    assert macros["genAcqGainEi"] == "$+15.00$"
    # threshold adds 4 points per cell but fthree is incomplete, so its
    # vector is fone 19 and ftwo 24, mean 21.5, not the 19 a four-cell mean
    # over all three families would give.
    assert macros["genAcqGainThreshold"] == "$+21.50$"
    assert macros["genAcqVsEiThreshold"] == "$+4.00$"


def test_table_is_well_formed_on_a_partial_sweep(sweep):
    gen.main()
    table = (sweep / "table.tex").read_text(encoding="utf-8")
    cols = len(re.search(r"\\begin\{tabular\}\{([a-z|]+)\}", table).group(1))
    for line in table.splitlines():
        if line.startswith("%") or "&" not in line:
            continue
        assert line.rstrip().endswith("\\\\"), f"row lost its break: {line}"
        if "multicolumn" not in line:
            assert line.count("&") + 1 == cols, f"wrong width: {line}"
    assert table.count("\\begin{tabular}") == table.count("\\end{tabular}") == 1


def test_macros_are_uniquely_named_and_prefixed(sweep):
    gen.main()
    text = (sweep / "macros.tex").read_text(encoding="utf-8")
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", text)
    assert len(names) == len(set(names))
    assert all(n.startswith(("genAcq", "genDiv")) for n in names)


def test_the_divergence_audit_is_optional(sweep):
    """It is produced by a separate, slower script. Its absence must leave the
    table intact rather than failing the whole generation."""
    gen.main()
    macros = macros_of(sweep / "macros.tex")
    assert not any(n.startswith("genDiv") for n in macros)
    assert (sweep / "table.tex").exists()


def test_the_divergence_audit_is_read_when_present(sweep, monkeypatch):
    """And when it is there, its verdict reaches the macros, including the
    one number the claim rests on: how many campaigns bought something else."""
    path = sweep / "divergence.json"
    path.write_text(json.dumps({"summary": {
        "campaigns_compared": 2560, "campaigns_differing": 3,
        "campaigns_buying_a_different_set": 0, "rounds_reordered": 3,
        "rounds_replaced": 0, "cells_compared": 10,
        "cells_with_a_difference": 3, "jitter_scale": 1e-12,
        "max_gap_inside_batch": 1.7e-12, "rounds_with_any_exact_zero": 2}}),
        encoding="utf-8")
    monkeypatch.setattr(gen, "DIVERGENCE", path)
    gen.main()
    macros = macros_of(sweep / "macros.tex")
    assert macros["genDivCampaigns"] == "2{,}560"
    assert macros["genDivDifferentSet"] == "0"
    assert macros["genDivReordered"] == "3"
    assert macros["genDivReplaced"] == "0"
    assert macros["genDivJitter"] == "$1\\times 10^{-12}$"


def test_rerunning_changes_nothing(sweep):
    gen.main()
    first = [(sweep / n).read_bytes()
             for n in ("table.tex", "macros.tex", "gen.json")]
    gen.main()
    second = [(sweep / n).read_bytes()
              for n in ("table.tex", "macros.tex", "gen.json")]
    assert first == second


def test_a_protocol_mismatch_is_refused_not_averaged(sweep):
    """The history is per family in this sweep, so a cell rerun at another
    history is not a pair. Comparing it anyway would attribute a history
    change to the acquisition rule."""
    path = sweep / "generality" / "gen_threshold_fone_b10.json"
    art = json.loads(path.read_text(encoding="utf-8"))
    art["history"] = 20
    path.write_text(json.dumps(art), encoding="utf-8")
    gen.main()
    audit = json.loads((sweep / "gen.json").read_text(encoding="utf-8"))
    assert any("differ in protocol" in n for n in audit["protocol_mismatches"])
    contrast = next(c for c in audit["contrasts"] if c["rule"] == "threshold")
    assert "fone_b10" not in contrast["cell_values"]


def test_a_sweep_without_the_baseline_refuses_to_report(sweep):
    for path in (sweep / "generality").glob("gen_ei_*.json"):
        path.unlink()
    with pytest.raises(SystemExit, match="no 'ei' cells"):
        gen.main()


# ---------------------------------------------------------------------------
# the completed sweep, which is the only state Block 2 may be typeset from

SEVEN = [f"f{i}" for i in range(1, 8)]


@pytest.fixture
def full_sweep(tmp_path, monkeypatch):
    """All 14 cells present for all three rules, over seven families.

    Every other fixture here is deliberately partial, because a partial sweep
    is what sits on disk while the study runs. That leaves the finished state
    untested, and the finished state is the one the manuscript is typeset
    from: it is where the signed-rank floor reaches 2/2**7, where the Holm
    floor over two contrasts first drops under 0.05, and where the Holm
    verdict flips. A bug reachable only there would surface at the worst
    possible moment, so it is exercised here instead.
    """
    res = tmp_path / "generality"
    res.mkdir()
    # Gains rise across families so no two are tied: the signed-rank test then
    # runs exact and returns its floor, which is what the macros must show.
    for i, fam in enumerate(SEVEN):
        for b in (10, 20):
            d = 0.05 + 0.01 * i + (0.002 if b == 20 else 0.0)
            (res / f"gen_ei_{fam}_b{b}.json").write_text(
                json.dumps(artefact(fam, b, "ei", d)), encoding="utf-8")
            (res / f"gen_logei_{fam}_b{b}.json").write_text(
                json.dumps(artefact(fam, b, "logei", d)), encoding="utf-8")
            (res / f"gen_threshold_{fam}_b{b}.json").write_text(
                json.dumps(artefact(fam, b, "threshold", d + 0.03)),
                encoding="utf-8")

    cells = " ".join(f"{f}:{b}" for f in SEVEN for b in (10, 20))
    driver = tmp_path / "07_generality.sh"
    driver.write_text(f'GEN_CELLS="${{GEN_CELLS:-{cells}}}"\n', encoding="utf-8")

    monkeypatch.setattr(gen, "RESULTS", res)
    monkeypatch.setattr(gen, "DRIVER", driver)
    monkeypatch.setattr(gen, "OUT_TABLE", tmp_path / "table.tex")
    monkeypatch.setattr(gen, "OUT_MACROS", tmp_path / "macros.tex")
    monkeypatch.setattr(gen, "OUT_JSON", tmp_path / "gen.json")
    monkeypatch.setattr(gen, "DIVERGENCE", tmp_path / "absent.json")
    return tmp_path


def test_a_complete_sweep_reports_every_cell_and_every_family(full_sweep):
    gen.main()
    macros = macros_of(full_sweep / "macros.tex")
    assert macros["genAcqExpectedCells"] == "14"
    assert macros["genAcqExpectedFamilies"] == "7"
    for tag in ("Ei", "Logei", "Threshold"):
        assert macros[f"genAcqCells{tag}"] == "14/14"
        assert macros[f"genAcqFamilies{tag}"] == "7"


def test_the_floor_and_its_holm_consequence_at_seven_families(full_sweep):
    """The sentence Block 2 turns on. At seven families the floor is 2/2**7
    and twice it clears 0.05, which six families cannot do however large the
    effect. These macros are what the prose states, so they are asserted
    exactly rather than approximately."""
    gen.main()
    macros = macros_of(full_sweep / "macros.tex")
    assert macros["genAcqInferenceFamilies"] == "7"
    assert macros["genAcqPFloor"] == "0.015625"
    assert macros["genAcqHolmFloor"] == "0.03125"
    assert 2 * (2 / 2 ** 7) < 0.05
    # The verdict is carried only in a form that states its own cause.
    stmt = macros["genAcqFloorStatement"]
    assert "clears" in stmt and "cannot clear" not in stmt
    assert "7 families" in stmt
    assert "0.015625" in stmt and "0.03125" in stmt


def test_the_verdict_flips_but_never_without_the_count_that_flipped_it(sweep):
    """The converse of the test above, and the reason the pair exists.

    At three families the Holm floor is 0.5 and no result can clear 0.05; at
    seven it is 0.03125 and a unanimous one can. The verdict therefore turns
    on n alone, and nothing about any acquisition rule. What this asserts is
    that the only macro carrying the verdict also carries n and both floors,
    so a sentence built from it cannot keep the conclusion while the evidence
    underneath it changes.
    """
    gen.main()
    macros = macros_of(sweep / "macros.tex")
    assert macros["genAcqInferenceFamilies"] == "3"
    stmt = macros["genAcqFloorStatement"]
    assert "cannot clear" in stmt
    assert "3 families" in stmt
    assert macros["genAcqPFloor"] in stmt
    assert macros["genAcqHolmFloor"] in stmt


def test_no_macro_of_this_generator_states_a_bare_verdict(sweep):
    """The defect this guards against, stated as a rule rather than a case.

    A macro whose entire value is "yes" or "no" reads in prose as a finding,
    but here it is a function of the family count: the sweep gaining its
    seventh family would flip the word with no new observation behind it.
    Forbidding the shape outright is what keeps such a sentence from being
    written at all, which is cheaper than catching it in proof.
    """
    gen.main()
    macros = macros_of(sweep / "macros.tex")
    bare = sorted(k for k, v in macros.items()
                  if v.strip().lower() in ("yes", "no"))
    assert bare == [], f"macros stating a bare verdict: {bare}"


def test_a_complete_sweep_still_renders_a_well_formed_table(full_sweep):
    gen.main()
    table = (full_sweep / "table.tex").read_text(encoding="utf-8")
    cols = len(re.search(r"\\begin\{tabular\}\{([a-z|]+)\}", table).group(1))
    for line in table.splitlines():
        if line.startswith("%") or "&" not in line:
            continue
        assert line.rstrip().endswith("\\\\"), f"row lost its break: {line}"
        if "multicolumn" not in line:
            assert line.count("&") + 1 == cols, f"wrong width: {line}"
    assert table.count("\\begin{tabular}") == table.count("\\end{tabular}") == 1
    assert "14/14" in table


def test_logei_identical_to_ei_is_counted_not_tested(full_sweep):
    """With logEI bit-identical to EI in all 14 cells the agreement is a
    count, and no p-value is invented for a difference that is exactly zero."""
    gen.main()
    macros = macros_of(full_sweep / "macros.tex")
    assert macros["genAcqIdenticalLogei"] == "14/14"
    assert macros["genAcqAucIdenticalLogei"] == "14/14"
    assert macros["genAcqMaxDiffLogei"] == "$0$"
    assert macros["genAcqAucDiffCountLogei"] == "0"
    assert "genAcqVsEiLogei" not in macros


# ---------------------------------------------------------------------------
# the floor is written exactly, at both ends of the range

def test_identity_is_counted_per_campaign_not_per_cell_average(sweep):
    """The count the underflow answer rests on, at the resolution it claims.

    A cell holds one recall array per arm and one entry per campaign. Saying
    the two rules "agree in 13 cells" compares 13 averages; the referee's
    objection is about individual selections, so the evidence has to be
    counted where the selections are. Each cell contributes one comparison
    per arm and each comparison spans every repeat.
    """
    gen.main()
    m = macros_of(sweep / "macros.tex")
    cells_identical, cells_total = m["genAcqIdenticalLogei"].split("/")
    arms_identical, arms_total = m["genAcqArmCmpLogei"].split("/")
    assert int(arms_total) == 2 * int(cells_total), (
        "two arms per cell: stl and mt both have to be compared")
    assert arms_identical == arms_total, "the fixture is identical on recall"
    outcomes = int(m["genAcqOutcomesLogei"].replace(",", ""))
    assert outcomes == int(arms_total) * 2 * int(m["genAcqRepeats"]), (
        "every repeat of every arm of every shared cell is one outcome")
    assert outcomes > int(cells_total), (
        "the whole point is that this is a larger number than the cell count")


def test_a_difference_hidden_by_the_cell_mean_is_still_caught(tmp_path, monkeypatch):
    """The failure the per-campaign count exists to catch.

    Two runs can have identical cell means while disagreeing campaign by
    campaign: swap two repeats' values and the average does not move. A
    check built on recall_mean would call that identical and the prose
    would claim an agreement that is not there. This builds exactly that
    artefact and asserts the generator refuses to call it identical.
    """
    res = tmp_path / "generality"
    res.mkdir()
    for fam in ("fone", "ftwo"):
        for b in (10, 20):
            base = artefact(fam, b, "ei", 0.10, repeats=2)
            (res / f"gen_ei_{fam}_b{b}.json").write_text(
                json.dumps(base), encoding="utf-8")
            twin = json.loads(json.dumps(base))
            twin["acquisition"] = "logei"
            if (fam, b) == ("fone", 10):
                # same sum, same mean, different campaign by campaign
                arm = twin["arms"]["mt"]
                arm["recall"] = [arm["recall"][0] + 0.02,
                                 arm["recall"][1] - 0.02] + arm["recall"][2:]
                assert (sum(arm["recall"])
                        == pytest.approx(sum(base["arms"]["mt"]["recall"])))
            (res / f"gen_logei_{fam}_b{b}.json").write_text(
                json.dumps(twin), encoding="utf-8")

    driver = tmp_path / "07_generality.sh"
    driver.write_text('GEN_CELLS="${GEN_CELLS:-fone:10 fone:20 ftwo:10 '
                      'ftwo:20}"\n', encoding="utf-8")
    monkeypatch.setattr(gen, "RESULTS", res)
    monkeypatch.setattr(gen, "DRIVER", driver)
    monkeypatch.setattr(gen, "OUT_TABLE", tmp_path / "table.tex")
    monkeypatch.setattr(gen, "OUT_MACROS", tmp_path / "macros.tex")
    monkeypatch.setattr(gen, "OUT_JSON", tmp_path / "gen.json")
    monkeypatch.setattr(gen, "DIVERGENCE", tmp_path / "absent.json")
    gen.main()

    m = macros_of(tmp_path / "macros.tex")
    assert m["genAcqArmCmpLogei"] == "7/8", (
        "one of eight arm comparisons differs, so it must not be counted "
        f"as identical: got {m['genAcqArmCmpLogei']}")
    assert m["genAcqMaxDiffLogei"] != "$0$", (
        "a nonzero largest difference has to be reported, not rounded away")


def test_the_floor_is_written_exactly_not_rounded():
    """2/2**n is a dyadic rational, so it has an exact terminating decimal.
    A fixed field width loses that at both ends: four places turn 0.015625
    into 0.0156, six places truncate every floor from eight families down,
    and stripping trailing zeros from "1.000000" leaves a bare "1.".
    """
    assert gen.fmt_floor(1.0) == "1"
    assert gen.fmt_floor(0.5) == "0.5"
    assert gen.fmt_floor(0.0625) == "0.0625"
    assert gen.fmt_floor(0.03125) == "0.03125"
    assert gen.fmt_floor(0.015625) == "0.015625"
    assert gen.fmt_floor(0.0078125) == "0.0078125"
    for n in range(1, 13):
        floor = min(1.0, 2.0 ** (1 - n))
        rendered = gen.fmt_floor(floor)
        assert not rendered.endswith("."), f"n={n} left a trailing dot"
        assert float(rendered) == floor, f"n={n} rounded {floor} to {rendered}"


def test_an_exact_p_is_written_exactly_at_every_n_the_paper_can_reach():
    """The companion to the floor test, and a cutoff that was once too low.

    fmt_p sets a p exactly when its decimal expansion is short enough to be
    dyadic, and to three places otherwise. The cutoff was eight fractional
    digits, which is correct only up to nine families: an exact signed-rank
    p at twelve families has eleven digits, and a cell-level floor at
    fourteen has thirteen. Those would have been rounded to three places,
    turning 0.0001220703125 into 0.000 -- not a gap a reader could see and
    question, but a number gone entirely. The unit of inference here is the
    family, so n=14 is not reachable today; it is reachable by any
    cell-level test added later, which is why the bound is tested rather
    than the current use.
    """
    for n in range(2, 21):
        exact = 2.0 ** (1 - n)
        rendered = gen.fmt_p(exact)
        assert float(rendered) == exact, (
            f"the exact floor at n={n} rendered {rendered}, not {exact}")
        assert rendered == gen.fmt_floor(exact), (
            f"at n={n} the p and the floor are the same number but render "
            f"differently: {rendered} against {gen.fmt_floor(exact)}")
    # and a value that is not dyadic is still set to three places, so the
    # rule has not simply become "print everything".
    assert gen.fmt_p(0.034123456789012345) == "0.034"
    assert gen.fmt_p(None) == "---"


# ---------------------------------------------------------------------------
# six families beside seven, and the shrink-while-p-improves rule

def late_fixture(tmp_path, monkeypatch, late_gain):
    """Seven families, the seventh being LATE_FAMILY, with its gain settable.

    All gains are positive and distinct, so the signed-rank test runs exact at
    both sizes and returns its floor: 2/2**6 without the late family and
    2/2**7 with it. The p therefore always improves when the family arrives.
    Whether the effect also shrinks is what ``late_gain`` controls.
    """
    six = [f"f{i}" for i in range(1, 7)]
    fams = six + [gen.LATE_FAMILY]
    res = tmp_path / "generality"
    res.mkdir()
    for fam in fams:
        for b in (10, 20):
            if fam == gen.LATE_FAMILY:
                d = late_gain + (0.001 if b == 20 else 0.0)
            else:
                i = six.index(fam)
                d = 0.10 + 0.01 * i + (0.002 if b == 20 else 0.0)
            for acq in ("ei", "logei", "threshold"):
                (res / f"gen_{acq}_{fam}_b{b}.json").write_text(
                    json.dumps(artefact(fam, b, acq, d)), encoding="utf-8")

    cells = " ".join(f"{f}:{b}" for f in fams for b in (10, 20))
    driver = tmp_path / "07_generality.sh"
    driver.write_text(f'GEN_CELLS="${{GEN_CELLS:-{cells}}}"\n', encoding="utf-8")
    monkeypatch.setattr(gen, "RESULTS", res)
    monkeypatch.setattr(gen, "DRIVER", driver)
    monkeypatch.setattr(gen, "OUT_TABLE", tmp_path / "table.tex")
    monkeypatch.setattr(gen, "OUT_MACROS", tmp_path / "macros.tex")
    monkeypatch.setattr(gen, "OUT_JSON", tmp_path / "gen.json")
    monkeypatch.setattr(gen, "DIVERGENCE", tmp_path / "absent.json")
    return tmp_path


def test_the_late_family_is_reported_beside_the_six_without_it(tmp_path, monkeypatch):
    path = late_fixture(tmp_path, monkeypatch, late_gain=0.02)
    gen.main()
    m = macros_of(path / "macros.tex")
    assert m["genAcqExLateFamily"] == gen.family_label(gen.LATE_FAMILY)
    assert m["genAcqExLateFamilies"] == "6"
    assert m["genAcqExLatePFloor"] == "0.03125"
    assert m["genAcqExLateHolmFloor"] == "0.0625"
    # and the seven-family side, which is what the block leads with
    assert m["genAcqInferenceFamilies"] == "7"
    assert m["genAcqPFloor"] == "0.015625"
    assert m["genAcqHolmFloor"] == "0.03125"
    assert "7 families" in m["genAcqFloorStatement"]


def test_an_effect_that_shrinks_while_its_p_improves_is_named(tmp_path, monkeypatch):
    """The standing rule on this paper. A late family weaker than the six
    before it drags the mean down while halving the floor, so the result
    looks better and measures less. That must be stated, not merely
    derivable, so the generator names every rule it happens to."""
    path = late_fixture(tmp_path, monkeypatch, late_gain=0.02)
    gen.main()
    m = macros_of(path / "macros.tex")
    seven = float(m["genAcqGainEi"].strip("$+"))
    six = float(m["genAcqExLateGainEi"].strip("$+"))
    assert seven < six, "the late family should have lowered the mean"
    assert float(m["genAcqPEi"]) < float(m["genAcqExLatePEi"])
    assert "EI" in m["genAcqShrankWhilePImproved"]
    assert int(m["genAcqShrankCount"]) >= 1


def test_no_warning_when_the_late_family_does_not_weaken_the_result(tmp_path, monkeypatch):
    """The converse, so the flag cannot be one that is always on. A late
    family stronger than the six before it raises the mean as well as
    improving the p, and nothing is named."""
    path = late_fixture(tmp_path, monkeypatch, late_gain=0.40)
    gen.main()
    m = macros_of(path / "macros.tex")
    assert float(m["genAcqGainEi"].strip("$+")) > float(m["genAcqExLateGainEi"].strip("$+"))
    assert "genAcqShrankWhilePImproved" not in m
    assert "genAcqShrankCount" not in m


def test_the_comparison_is_absent_until_the_late_family_lands(sweep):
    """The partial sweep has no LATE_FAMILY in it, so no six-against-seven
    macro is emitted and prose using one fails to build rather than
    rendering a comparison the sweep has not got."""
    gen.main()
    m = macros_of(sweep / "macros.tex")
    assert not [k for k in m if k.startswith("genAcqExLate")]
    assert "genAcqShrankWhilePImproved" not in m
