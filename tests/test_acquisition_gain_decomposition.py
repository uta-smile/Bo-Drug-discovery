"""Splitting the rule-induced change in the gain into its two terms.

``scripts/acquisition_gain_decomposition.py`` subtracts one acquisition rule's
cells from another's and then takes the difference apart. Three things could
go wrong in ways the output would not show.

A cell could go missing and the generator could carry on, reporting a mean
over twelve cells under a heading that says thirteen. A whole arm could go
missing and the surviving arm could be averaged into a "gain", which is the
dangerous version because it produces a number rather than an error.

And the arithmetic could quietly stop being exact. Recall is a count out of k
averaged over n campaigns, so every quantity here is a dyadic rational, and
the family vector for the gain contrast contains a true tie in absolute value
at seven families: cathepsin at -235/128 against DPP at +235/128. Whether that
tie survives decides whether the exact signed-rank distribution may be used,
and the reported p swings between 0.0625 and 0.074 on it. Computing the
quantities as ``(a - b) * 100`` instead of from the integer counts destroys
the tie with a rounding error of four parts in 10^16. The tests below pin the
exactness, because a p value that depends on the order of a multiplication is
not a number this project is allowed to print.
"""

from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "acquisition_gain_decomposition",
    ROOT / "scripts" / "acquisition_gain_decomposition.py")
agd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agd)

PLAN = {"fone": [10, 20], "ftwo": [10, 20], "fthree": [10, 20]}


def artefact(family, budget, acquisition, *, stl, mt, repeats=2, k=10,
             history=50, digest=None, provenance=None):
    """One cell, built from integer hit counts so the test data is exact too.

    ``stl`` and ``mt`` are per-campaign counts out of ``k``. Writing the
    fixture in counts rather than in recall fractions keeps the test free of
    the very rounding it is checking for.
    """
    n = 2 * repeats
    assert len(stl) == len(mt) == n
    return {
        "family": family, "budget": budget, "acquisition": acquisition,
        "repeats": repeats, "batch": 10, "k": k, "history": history,
        "n_init": 10, "n_pool": 100, "seed": 0, "xi": 0.01, "beta": 2.0,
        "scaffold_split": False, "pile_frac": 0.02, "topk_capture": 5.0,
        "reach": 1.0, "avoid_weight": None, "basis_rank": None,
        "sd_scale": 1.0, "history_cluster": 0.0, "history_prefer_aux": 0.0,
        "history_excludes_top": False, "aux_permutations": [],
        "aux_permutation_scope": None, "seeding": {"mode": "random"},
        "per_target": {"A": {}, "B": {}},
        "provenance": provenance or {"source": "s.csv", "n_pool": 100},
        "digest": digest or {"history": "h" + family, "aux_value": "a" + family,
                             "init_design": "i" + family + str(budget)},
        "arms": {
            "stl": {"recall": [c / k for c in stl]},
            "mt": {"recall": [c / k for c in mt]},
        },
    }


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    """A partial sweep: EI missing one cell, threshold complete.

    The shape of the real one while JAK is unfinished, which is the state the
    generator has to be correct in rather than merely survive.
    """
    res = tmp_path / "generality"
    res.mkdir()
    # counts out of 10, four campaigns per cell
    cells = {
        ("fone", 10): {"ei": ([4, 4, 5, 5], [6, 6, 7, 7]),
                       "threshold": ([3, 3, 4, 4], [6, 7, 7, 8])},
        ("fone", 20): {"ei": ([5, 5, 6, 6], [7, 7, 8, 8]),
                       "threshold": ([4, 4, 5, 5], [7, 7, 8, 8])},
        ("ftwo", 10): {"ei": ([6, 6, 6, 6], [8, 8, 8, 8]),
                       "threshold": ([5, 5, 5, 5], [7, 7, 8, 8])},
        ("ftwo", 20): {"ei": ([7, 7, 7, 7], [9, 9, 9, 9]),
                       "threshold": ([6, 6, 7, 7], [9, 9, 9, 9])},
        ("fthree", 10): {"ei": ([3, 3, 3, 3], [5, 5, 5, 5]),
                         "threshold": ([3, 3, 3, 3], [6, 6, 6, 6])},
        ("fthree", 20): {"ei": ([4, 4, 4, 4], [6, 6, 6, 6]),
                         "threshold": ([4, 4, 4, 4], [7, 7, 7, 7])},
    }
    for (fam, b), arms in cells.items():
        for rule, (stl, mt) in arms.items():
            if rule == "ei" and (fam, b) == ("fthree", 20):
                continue                     # the cell still computing
            (res / f"gen_{rule}_{fam}_b{b}.json").write_text(
                json.dumps(artefact(fam, b, rule, stl=stl, mt=mt)),
                encoding="utf-8")
        # logEI reproduces EI exactly wherever EI exists, which is what makes
        # it a numerical control rather than a third rule.
        if (fam, b) != ("fthree", 20):
            stl, mt = arms["ei"]
            (res / f"gen_logei_{fam}_b{b}.json").write_text(
                json.dumps(artefact(fam, b, "logei", stl=stl, mt=mt)),
                encoding="utf-8")

    driver = tmp_path / "07_generality.sh"
    driver.write_text(
        '#   REPEATS=2 GEN_CELLS="fone:10" STAGE=covariance bash it\n'
        'GEN_CELLS="${GEN_CELLS:-fone:10 fone:20 ftwo:10 ftwo:20 '
        'fthree:10 fthree:20}"\n', encoding="utf-8")

    monkeypatch.setattr(agd, "RESULTS", res)
    monkeypatch.setattr(agd, "DRIVER", driver)
    monkeypatch.setattr(agd, "OUT_TABLE", tmp_path / "table.tex")
    monkeypatch.setattr(agd, "OUT_MACROS", tmp_path / "macros.tex")
    monkeypatch.setattr(agd, "OUT_JSON", tmp_path / "audit.json")
    return tmp_path


def macros_of(path):
    import re
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}",
                           path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# a dropped cell must change the answer, and must be visible in it

def test_a_dropped_cell_is_not_silently_averaged_over(sweep, monkeypatch):
    """The failure this generator is most likely to hide.

    Deleting one threshold cell leaves the rest well formed, so nothing
    crashes and every remaining number is individually correct. Only the
    counts say anything is missing, which is why they are macros rather than
    a console line.
    """
    assert agd.main([]) == 0
    before = macros_of(sweep / "macros.tex")
    full = json.loads((sweep / "audit.json").read_text())

    (agd.RESULTS / "gen_threshold_ftwo_b20.json").unlink()
    assert agd.main([]) == 0
    after = macros_of(sweep / "macros.tex")
    short = json.loads((sweep / "audit.json").read_text())

    assert int(before["ruleGainMatchedCells"]) == 5
    assert int(after["ruleGainMatchedCells"]) == 4
    assert before["ruleGainCellsRule"] == "6/6"
    assert after["ruleGainCellsRule"] == "5/6"
    # and the family that lost a budget leaves the headline inference set
    assert "FTWO" in before["ruleGainFamilyList"]
    assert "FTWO" not in after["ruleGainFamilyList"]
    assert full["result"]["complete"]["n_families"] > \
        short["result"]["complete"]["n_families"]


def test_a_dropped_arm_is_refused_rather_than_averaged(sweep):
    """An arm that goes missing must not become a gain.

    This is worse than a missing cell, because the surviving arm still has a
    mean and a mean still subtracts. The generator has to refuse the pair.
    """
    path = agd.RESULTS / "gen_threshold_fone_b10.json"
    art = json.loads(path.read_text())
    del art["arms"]["mt"]
    path.write_text(json.dumps(art), encoding="utf-8")

    assert agd.main([]) == 0
    audit = json.loads((sweep / "audit.json").read_text())
    assert "fone_b10" in audit["rejected_pairs"]
    assert "fone_b10" not in audit["result"]["cells"]
    macros = macros_of(sweep / "macros.tex")
    assert macros["ruleGainRejectedPairs"] == "1"


def test_a_truncated_arm_is_refused(sweep):
    """Equal-length arms, or no pairing. A shorter vector still has a mean."""
    path = agd.RESULTS / "gen_threshold_fone_b10.json"
    art = json.loads(path.read_text())
    art["arms"]["mt"]["recall"] = art["arms"]["mt"]["recall"][:2]
    path.write_text(json.dumps(art), encoding="utf-8")
    keys, rejected, _ = agd.matched(agd.load())
    assert ("fone", 10) not in keys
    assert rejected and rejected[0][1]["arms"]


def test_a_pair_that_differs_on_history_is_refused(sweep):
    """Two rules on two different histories is not a rule contrast."""
    path = agd.RESULTS / "gen_threshold_fone_b10.json"
    art = json.loads(path.read_text())
    art["history"] = 20
    path.write_text(json.dumps(art), encoding="utf-8")
    keys, rejected, _ = agd.matched(agd.load())
    assert ("fone", 10) not in keys
    assert rejected[0][1]["fields"] == ["history"]


def test_a_pair_that_differs_on_a_digest_is_refused(sweep):
    """The check no config comparison can make.

    Every recorded field can agree while the two runs drew different
    histories, if anything upstream of the seed moved. The digest is the only
    thing that notices.
    """
    path = agd.RESULTS / "gen_threshold_fone_b10.json"
    art = json.loads(path.read_text())
    art["digest"]["init_design"] = "moved"
    path.write_text(json.dumps(art), encoding="utf-8")
    keys, rejected, _ = agd.matched(agd.load())
    assert ("fone", 10) not in keys
    assert rejected[0][1]["digests"] == ["init_design"]


def test_two_files_running_the_same_rule_are_not_a_contrast(sweep):
    """A mislabelled file agrees on every field a field check compares."""
    path = agd.RESULTS / "gen_threshold_fone_b10.json"
    art = json.loads(path.read_text())
    art["acquisition"] = "ei"
    path.write_text(json.dumps(art), encoding="utf-8")
    keys, rejected, _ = agd.matched(agd.load())
    assert ("fone", 10) not in keys
    assert rejected[0][1]["same_rule"]


# ---------------------------------------------------------------------------
# the arithmetic

def test_cell_quantities_come_from_integer_counts():
    counts = {"k": 10, "arms": {"stl": {"recall": [0.4, 0.3]},
                                "mt": {"recall": [0.6, 0.6]}}}
    q = agd.cell_quantities(counts)
    assert q["exact"] is True
    assert q["gain"] == float(Fraction(100 * (12 - 7), 10 * 2))
    assert q["mt"] == 60.0
    assert q["stl"] == 35.0


def test_a_metric_that_is_not_a_count_falls_back_and_says_so():
    """Exactness is claimed only where it has been established."""
    odd = {"k": 10, "arms": {"stl": {"recall": [0.41, 0.33]},
                             "mt": {"recall": [0.62, 0.64]}}}
    q = agd.cell_quantities(odd)
    assert q["exact"] is False


def test_the_exact_tie_in_the_real_family_vector_is_detected():
    """The regression this file exists for.

    At seven families cathepsin and DPP land on -235/128 and +235/128 points.
    Computing the cells as ``(mt - stl) * 100`` instead of from the counts
    perturbs cathepsin b55 by 4e-16, the tie vanishes, and the signed-rank
    test is wrongly allowed to call itself exact. The p moves from 0.074 to
    0.0625 at six families and from 0.042 to 0.046875 at seven.
    """
    cells = agd.load()
    if "ei" not in cells or "threshold" not in cells:
        pytest.skip("the generality sweep is not on disk")
    plan, _ = agd.expected_cells()
    keys, _, _ = agd.matched(cells)
    result = agd.decompose(cells, keys, plan)

    assert result["exact_arithmetic"] is True
    gain = result["all"]["gain"]
    values = gain["family_values"]
    assert abs(values["cathepsin"]) == abs(values["dpp"])
    assert Fraction(values["cathepsin"]).limit_denominator(10 ** 6) \
        == Fraction(-235, 128)
    assert gain["ties"] == 1
    assert gain["p_exact"] is False, (
        "an exact signed-rank p on a tied vector assumes a null distribution "
        "this data does not satisfy")


def test_the_decomposition_closes():
    """gain = mt - stl, at every level. A split whose parts do not sum is not
    a split, and the residual is emitted so prose can say it is zero."""
    cells = agd.load()
    if "ei" not in cells or "threshold" not in cells:
        pytest.skip("the generality sweep is not on disk")
    plan, _ = agd.expected_cells()
    keys, _, _ = agd.matched(cells)
    result = agd.decompose(cells, keys, plan)
    for name in ("complete", "all"):
        assert result[name]["additivity_residual"] == 0.0
    for cell, v in result["per_cell"].items():
        assert v["gain"] == pytest.approx(v["mt"] - v["stl"], abs=1e-12), cell


def test_the_decomposition_closes_on_synthetic_data_too(sweep):
    plan, _ = agd.expected_cells()
    keys, _, _ = agd.matched(agd.load())
    result = agd.decompose(agd.load(), keys, plan)
    assert result["complete"]["additivity_residual"] == 0.0


# ---------------------------------------------------------------------------
# inference sets

def test_a_family_missing_a_budget_stays_out_of_the_headline_set():
    keys = [("fone", 10), ("fone", 20), ("ftwo", 10)]
    assert agd.complete_families(keys, PLAN) == ["fone"]


def test_completeness_falls_back_on_observed_budgets_without_a_driver():
    keys = [("fone", 10), ("fone", 20), ("ftwo", 10)]
    assert agd.complete_families(keys, {}) == ["fone", "ftwo"]


def test_both_inference_sets_are_emitted_and_carry_different_n(sweep):
    """The two sets disagree on the real sweep about how the movement splits,
    so neither may be the only one in the file."""
    assert agd.main([]) == 0
    m = macros_of(sweep / "macros.tex")
    assert m["ruleGainFamilies"] != m["ruleGainAllFamFamilies"]
    assert m["ruleGainDelta"] != m["ruleGainDeltaAllFam"]
    assert m["ruleGainPFloor"] != m["ruleGainAllFamPFloor"]


def test_the_share_of_movement_is_not_quotable_from_latex(sweep):
    """The ratio exists in the audit trail and in no macro.

    |stl| / (|stl| + |mt|) is a ratio of two components neither of which is
    distinguishable from zero, and on the real sweep it moves from 0.49 to
    0.73 on nothing but whether the unfinished family is counted. A reader
    handed the larger number reads it as a measured attribution. Keeping it
    out of the LaTeX layer is the only thing that stops a sentence citing it;
    a rename would not, because a name does not stop a citation.
    """
    assert agd.main([]) == 0
    text = (sweep / "macros.tex").read_text(encoding="utf-8")
    assert "Share" not in text
    assert "CarriedBy" not in text
    audit = json.loads((sweep / "audit.json").read_text())
    for name in ("complete", "all"):
        block = audit["result"][name]
        assert "baseline_share_not_quotable" in block
        assert "not for prose" in block["baseline_share_note"]


def test_the_wider_inference_set_carries_its_own_caveat(sweep):
    """"Seven families" and "13 of 14 cells" are the same fact seen twice, and
    a reader meeting the first will not infer the second."""
    assert agd.main([]) == 0
    m = macros_of(sweep / "macros.tex")
    assert m["ruleGainAllFamCaveat"] == "FTHREE on one of its 2 budgets"


def test_the_signed_rank_floor_is_written_exactly(sweep):
    assert agd.main([]) == 0
    m = macros_of(sweep / "macros.tex")
    # two complete families here, so 2/2**2
    assert m["ruleGainPFloor"] == "0.5"
    assert m["ruleGainAllFamPFloor"] == "0.25"


def test_the_plan_is_read_from_the_real_driver():
    plan, source = agd.expected_cells()
    assert source == "07_generality.sh"
    assert len(plan) == 7, "the sweep is a seven-family study"
    assert sum(len(b) for b in plan.values()) == 14
    assert plan["cathepsin"] == [37, 55]


def test_a_missing_driver_is_reported_rather_than_guessed(tmp_path, monkeypatch):
    monkeypatch.setattr(agd, "DRIVER", tmp_path / "absent.sh")
    plan, source = agd.expected_cells()
    assert plan == {} and source == "unavailable"


# ---------------------------------------------------------------------------
# the control

def test_logei_is_reported_as_a_control_and_is_bit_identical_to_ei():
    """Any sentence that counts three acquisition rules is wrong by one.

    logEI is a strictly increasing transform of EI, so it cannot reorder
    candidates. The check is counted at campaign resolution because that is
    the number that answers the underflow objection: not that two averages
    agreed, but that no single campaign disagreed.
    """
    cells = agd.load()
    if "ei" not in cells or "logei" not in cells:
        pytest.skip("the generality sweep is not on disk")
    ident = agd.control_identity(cells)
    assert ident["max_abs_difference"] == 0.0
    assert ident["cells_identical"] == ident["n_cells"]
    assert ident["arms_identical"] == ident["arms_compared"]
    assert ident["outcomes"] == ident["arms_compared"] * 128


def test_when_the_baseline_completes_its_family_vector_must_equal_the_controls():
    """The sweep's own consistency condition, stated so it will fire.

    While EI is short of JAK the two rules cover different cells, so only the
    shared ones can be compared. The moment EI completes, the two must agree
    family for family, because the control cannot select differently. If this
    ever fails the sweep is broken, not the statistics.
    """
    cells = agd.load()
    if "ei" not in cells or "logei" not in cells:
        pytest.skip("the generality sweep is not on disk")
    plan, _ = agd.expected_cells()
    shared = sorted(set(cells["ei"]) & set(cells["logei"]))
    fams = agd.complete_families(shared, plan)

    def family_gain(rule):
        per = {k: agd.cell_quantities(cells[rule][k])["gain"] for k in shared}
        return agd.to_families(per, fams)

    assert family_gain("ei") == family_gain("logei")

    if len(cells["ei"]) == sum(len(b) for b in plan.values()):
        # EI has finished: the comparison is no longer restricted, and the
        # whole-sweep means must coincide to the last bit.
        every = sorted(set(cells["ei"]) & set(cells["logei"]))
        allfams = agd.complete_families(every, plan)
        assert len(allfams) == 7
        a = agd.to_families({k: agd.cell_quantities(cells["ei"][k])["gain"]
                             for k in every}, allfams)
        b = agd.to_families({k: agd.cell_quantities(cells["logei"][k])["gain"]
                             for k in every}, allfams)
        assert a == b
        assert np.mean(list(a.values())) == np.mean(list(b.values()))


# ---------------------------------------------------------------------------
# the headline, which is a count rather than a test

def test_discordant_cells_are_found_and_named(sweep):
    """A cell is discordant when the reported gain rises and the multitask arm
    recovers fewer hits.

    ``ftwo_b10`` is built that way: the gain goes 20 -> 25 points while the
    multitask arm goes 80 -> 75. ``fone_b20`` is the near miss that must NOT
    be counted, because its gain rises on a falling baseline alone and its
    multitask arm does not move at all. A test that accepted a flat arm would
    pass on a generator using ``<=`` and would inflate the count the finding
    rests on.
    """
    plan, _ = agd.expected_cells()
    cells = agd.load()
    keys, _, _ = agd.matched(cells)
    result = agd.decompose(cells, keys, plan)
    d = result["discordant"]
    assert "ftwo_b10" in d["cells"]
    assert "fone_b20" not in d["cells"]
    assert result["per_cell"]["fone_b20"]["gain"] > 0
    assert result["per_cell"]["fone_b20"]["mt"] == 0
    for cell in d["cells"]:
        per = result["per_cell"][cell]
        assert per["gain"] > 0 and per["mt"] < 0


def test_the_real_sweep_has_the_discordant_cells_the_finding_rests_on():
    cells = agd.load()
    if "ei" not in cells or "threshold" not in cells:
        pytest.skip("the generality sweep is not on disk")
    plan, _ = agd.expected_cells()
    keys, _, _ = agd.matched(cells)
    d = agd.decompose(cells, keys, plan)["discordant"]
    assert d["n"] == 6
    assert d["n_families"] == 4
    assert set(d["cells"]) == {"dpp_b66", "dpp_b99", "hdac_b125",
                               "jak_b200", "pi3k_b130", "pi3k_b195"}
    # The coarseness answer. One step would be a rounding artefact; the
    # smallest decline here spans eight of them.
    assert d["quantum_points"] == pytest.approx(100 / (10 * 128))
    assert d["min_decline_steps"] >= 8


# ---------------------------------------------------------------------------
# the artefacts

def test_the_generated_files_say_what_wrote_them(sweep):
    assert agd.main([]) == 0
    for name in ("table.tex", "macros.tex"):
        first = (sweep / name).read_text(encoding="utf-8").splitlines()[0]
        assert first.startswith("% Generated by "
                                "scripts/acquisition_gain_decomposition.py")


def test_the_table_closes_the_tabular_the_way_its_siblings_do(sweep):
    """No trailing ``%``.

    ``scripts/family_inference_audit.py`` explains the rule the generated
    tables follow, which is preserve the current rendering rather than always
    comment the newline. ``table_design_cells`` carries a ``%`` because it
    replaced rows already typed in the supplement and had to match them; a
    table that has never shipped has no prior rendering to preserve, and its
    twenty-two siblings, including the generality table it will be read
    beside, end without one. A ``%`` here would set this table 1.5pt off from
    the one above it.
    """
    assert agd.main([]) == 0
    text = (sweep / "table.tex").read_text(encoding="utf-8")
    assert text.rstrip("\r\n").endswith("\\end{tabular}")
    assert not text.rstrip("\r\n").endswith("\\end{tabular}%")


def test_the_artefact_states_its_own_coverage(sweep):
    """"13 of 14" has to be derived, or it keeps rendering after the driver's
    cell list moves and is wrong by exactly the amount nobody checks."""
    assert agd.main([]) == 0
    m = macros_of(sweep / "macros.tex")
    assert m["ruleGainExpectedCells"] == "6"
    assert m["ruleGainPlanSource"] == "07_generality.sh"
    assert m["ruleGainCellsBaseline"] == "5/6"
    assert m["ruleGainCellsRule"] == "6/6"
    assert m["ruleGainSweepState"] == "partial"


def test_the_sweep_state_flips_to_complete_when_the_last_cell_lands(sweep):
    """Robust to EI at 13/14 now and 14/14 soon, and it says which it used."""
    (agd.RESULTS / "gen_ei_fthree_b20.json").write_text(
        json.dumps(artefact("fthree", 20, "ei",
                            stl=[4, 4, 4, 4], mt=[6, 6, 6, 6])),
        encoding="utf-8")
    assert agd.main([]) == 0
    m = macros_of(sweep / "macros.tex")
    assert m["ruleGainCellsBaseline"] == "6/6"
    assert m["ruleGainSweepState"] == "complete"
    assert m["ruleGainMatchedCells"] == "6"
    # The two inference sets have converged, so the caveat retires and the
    # sensitivity block goes with it rather than restating the rows above.
    assert m["ruleGainFamilies"] == m["ruleGainAllFamFamilies"] == "3"
    assert m["ruleGainAllFamCaveat"] == "every family at every budget"
    assert "Sensitivity" not in (sweep / "table.tex").read_text(
        encoding="utf-8")


def test_the_match_check_reports_its_own_size(sweep):
    """"verified matched" is an assurance; a count is a fact."""
    assert agd.main([]) == 0
    m = macros_of(sweep / "macros.tex")
    assert m["ruleGainProtocolFields"] == str(len(agd.PROTOCOL_FIELDS))
    assert m["ruleGainDigestFields"] == str(len(agd.DIGEST_FIELDS))
    per_pair = len(agd.PROTOCOL_FIELDS) + len(agd.DIGEST_FIELDS) + 1 + 4
    assert int(m["ruleGainMatchComparisons"].replace("{,}", "")) == 5 * per_pair


def test_every_macro_the_table_implies_is_present(sweep):
    assert agd.main([]) == 0
    m = macros_of(sweep / "macros.tex")
    for tag in ("Delta", "Stl", "Mt"):
        for suffix in ("", "Ci", "P", "PHolm", "Pos", "Exact", "PMethod"):
            assert f"ruleGain{tag}{suffix}" in m, f"{tag}{suffix}"
            allfam = f"ruleGain{tag}AllFam{suffix}"
            assert allfam in m, allfam
        assert f"ruleGain{tag}CellPos" in m
    for name in ("ruleGainDiscordant", "ruleGainDiscordantCells",
                 "ruleGainDiscordantFamilies", "ruleGainQuantum",
                 "ruleGainMinDeclineSteps", "ruleGainExactArithmetic",
                 "ruleGainHolmFamily", "ruleGainHolmSize",
                 "ruleGainControlCells", "ruleGainControlOutcomes"):
        assert name in m


def test_holm_is_a_step_down_over_the_named_family():
    out = agd.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert out["a"] == pytest.approx(0.03)
    assert out["b"] == pytest.approx(0.08)
    assert out["c"] == pytest.approx(0.5)
    # monotone: an adjusted p never falls below one adjusted before it
    assert out["a"] <= out["b"] <= out["c"]


def test_p_values_are_set_exactly_when_they_are_exact():
    assert agd.fmt_p(0.03125) == "0.03125"
    assert agd.fmt_p(0.015625) == "0.015625"
    assert agd.fmt_p(0.04215345023570544) == "0.042"
    assert agd.fmt_p(None) == "---"
