"""The S8.1 and S8.3 generator, and the drift it exists to prevent.

``scripts/revision_controls_tables.py`` was written because supplement tables
S16 and S17 were hand-typed. A seventh protein family entered the study, every
generated table moved with it, and these two did not, so the supplement carried
six-family numbers facing seven-family ones. The failure mode is not arithmetic.
It is a number in the document with no generator behind it, which no build can
fail on and no reader can detect.

So the tests here are mostly about provenance rather than values. A family
count must never be typed into the script. Macro names must be legal control
sequences, which is a constraint a generator can violate silently: TeX takes
letters only, so a metric key like ``r10`` capitalises into ``R10`` and the
build breaks far from the cause.

The tie-feasibility denominator gets the most attention because it is the one
number here assembled from two sources. Its numerator is stored in the crossed
archive; its denominator is a shape. Taking that shape from the module that
writes the archive rather than from the archive itself produced a real error:
the module's arm tuple gained the uninformative reference arm while the summary
on disk predated it, and the denominator grew to cover checks the stored
numerator never examined.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "revision_controls_tables",
    ROOT / "scripts" / "revision_controls_tables.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

SOURCE = (ROOT / "scripts" / "revision_controls_tables.py").read_text(
    encoding="utf-8")
MACROS = ROOT / "report" / "generated" / "macros_revision_controls.tex"
TABLES = (ROOT / "report" / "generated" / "table_robust.tex",
          ROOT / "report" / "generated" / "table_next.tex")


def macros_of(path):
    """Only letters-only names match, which is the point: an illegal name
    does not come back as a wrong value, it vanishes from this dict."""
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}",
                           path.read_text(encoding="utf-8")))


def summary_json(arms, cases=896, budgets=2, ambiguous=1723, families=7):
    """A crossed-archive summary with only the fields the counter reads."""
    gains = {a: 0.0 for a in arms}
    return {"families": {f"f{i}": {"gains": dict(gains)}
                         for i in range(families)},
            "audit": {"cases": cases,
                      "budget_campaigns_per_arm": cases * budgets,
                      "tie_ambiguous_recall_checks": ambiguous}}


# ---------------------------------------------------------------------------
# the tie denominator follows the archive, not a constant

def test_denominator_counts_the_arms_the_archive_scored():
    five = gen.tie_counts(summary_json(("stl", "MM", "MP", "PM", "PP")))
    assert five["checks"] == 896 * 5 * 2 == 8960
    assert five["arms"] == ("stl", "MM", "MP", "PM", "PP")
    assert five["budgets_per_case"] == 2
    assert five["ambiguous"] == 1723


def test_a_sixth_arm_in_the_archive_moves_the_denominator():
    """The regression this function exists for. When the archive is rescored
    with the uninformative arm the denominator must grow with it, and not
    before: a stored numerator and a current constant describe different runs."""
    six = gen.tie_counts(summary_json(("stl", "MM", "MP", "PM", "PP", "QQ")))
    assert six["checks"] == 896 * 6 * 2 == 10752


def test_the_live_archive_is_what_the_macros_report():
    """Whatever the arm tuple in ``summarize_crossed_auxiliary`` says today,
    the emitted denominator equals the archive's own shape."""
    import json
    tie = gen.tie_counts(json.loads(
        gen.CROSSED_SUMMARY.read_text(encoding="utf-8")))
    macros = macros_of(MACROS)
    assert macros["cutoffTieChecks"] == gen.thousands(tie["checks"])
    assert macros["cutoffTieAmbiguous"] == gen.thousands(tie["ambiguous"])
    assert tie["checks"] == tie["cases"] * len(tie["arms"]) * tie["budgets_per_case"]
    assert tie["ambiguous"] <= tie["checks"], "more ambiguous checks than checks"


def test_an_archive_scoring_different_arms_per_family_is_refused():
    bad = summary_json(("stl", "MM"))
    bad["families"]["f0"]["gains"]["QQ"] = 0.0
    with pytest.raises(SystemExit, match="different arms"):
        gen.tie_counts(bad)


def test_a_case_count_that_does_not_divide_is_refused():
    bad = summary_json(("stl", "MM"))
    bad["audit"]["budget_campaigns_per_arm"] = 897
    with pytest.raises(SystemExit, match="whole number of budgets"):
        gen.tie_counts(bad)


# ---------------------------------------------------------------------------
# macro names TeX will accept

def test_every_emitted_macro_name_is_a_legal_control_sequence():
    """``\\cutoffCOneR10`` is not a name TeX accepts. A generator that builds
    stems by capitalising a metric key emits one without noticing."""
    declared = re.findall(r"\\newcommand\{\\([^}]+)\}",
                          MACROS.read_text(encoding="utf-8"))
    assert declared, "the macro file declares nothing"
    illegal = [n for n in declared if not n.isalpha()]
    assert illegal == [], f"TeX takes letters only: {illegal}"


def test_macro_names_are_unique_and_carry_a_subsection_prefix():
    declared = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}",
                          MACROS.read_text(encoding="utf-8"))
    assert len(declared) == len(set(declared))
    assert all(n.startswith(("cutoff", "replay")) for n in declared)


def test_metric_stems_are_spelled_out_rather_than_derived_from_the_key():
    for key, _heading, stem in gen.METRICS:
        assert stem.isalpha()
        assert not any(ch.isdigit() for ch in stem)
    assert dict((k, s) for k, _h, s in gen.METRICS)["r10"] == "RecallTen"


def test_numeral_spells_counts_for_macro_names():
    assert gen.numeral(7) == "Seven"
    assert gen.numeral(0) == "Zero"
    with pytest.raises(ValueError):
        gen.numeral(99)


# ---------------------------------------------------------------------------
# nothing here names a family or a count

def test_the_script_names_no_protein_family():
    """The whole defect was a document holding a family list nobody regenerates.
    A list in the generator would reintroduce it one layer down."""
    for family in ("cathepsin", "cyp", "dpp", "hdac", "jak", "mmp", "pi3k"):
        assert family not in SOURCE.lower(), f"{family} is named in the script"


def test_the_script_hard_codes_no_family_count():
    """Guarding the specific literals that would rot: a typed six or seven
    beside a family vector is exactly what put six-family numbers in a
    seven-family supplement."""
    body = "\n".join(line for line in SOURCE.splitlines()
                     if not line.strip().startswith("#"))
    for literal in (" == 6", " == 7", "range(6)", "range(7)"):
        assert literal not in body, f"{literal!r} is typed into the script"


def test_the_family_count_macros_agree_with_each_other():
    """S8.1 reads the crossed archive and S8.3 reads the replay artefact.
    They are different files, and a mismatch means one of them is stale."""
    macros = macros_of(MACROS)
    assert macros["cutoffFamilies"] == macros["replayFamilies"]


def test_the_emitted_floor_matches_the_emitted_family_count():
    macros = macros_of(MACROS)
    n = int(macros["cutoffFamilies"])
    assert float(macros["cutoffFloor"]) == pytest.approx(2 / 2 ** n)
    assert float(macros["cutoffLooFloor"]) == pytest.approx(2 / 2 ** (n - 1))


def test_a_floor_is_set_exactly_rather_than_rounded():
    """``0.015625`` rounded to three decimals is ``0.016``, and a p-value
    printed beside it as ``0.016`` looks like a number near the floor instead
    of the floor itself. A p equal to its floor says the families were
    unanimous and says nothing about the effect size, so the reader has to be
    able to see the two as equal."""
    assert gen.exact(2 / 2 ** 7) == "0.015625"
    assert gen.exact(2 / 2 ** 6) == "0.03125"
    assert gen.exact(3 * 2 / 2 ** 7) == "0.046875"
    macros = macros_of(MACROS)
    assert "0.016" not in macros["cutoffFloor"]
    for name in ("cutoffFloor", "cutoffLooFloor"):
        assert float(macros[name]).is_integer() or len(
            macros[name].split(".")[1]) > 3, f"{name} looks rounded"


def test_leaving_one_family_out_is_reported_as_a_range_not_a_p_value():
    """The leave-one-out cannot rescue the inference: every omission returns
    the test to the n-1 floor. The macros must not offer a number that could
    be read as a surviving significance claim."""
    macros = macros_of(MACROS)
    lo, hi = macros["cutoffLooCOneRecallTen"].split("--")
    assert float(lo) <= float(hi)
    assert macros["cutoffLooCOneRecallTenLow"] == lo
    assert macros["cutoffLooCOneRecallTenHigh"] == hi
    assert not any(n.startswith("cutoffLoo") and n.endswith("P")
                   for n in macros)


# ---------------------------------------------------------------------------
# prose helpers stay grammatical at any length

def test_listing_reads_as_english_at_every_length():
    assert gen.listing([]) == ""
    assert gen.listing(["A"]) == "A"
    assert gen.listing(["A", "B"]) == "A and B"
    assert gen.listing(["A", "B", "C"]) == "A, B and C"
    assert gen.listing(iter(["A", "B"])) == "A and B"


def test_thousands_uses_the_latex_separator():
    assert gen.thousands(8960) == "8{,}960"
    assert gen.thousands(896) == "896"


# ---------------------------------------------------------------------------
# the tables are well formed

@pytest.mark.parametrize("path", TABLES, ids=lambda p: p.name)
def test_table_is_a_single_well_formed_tabular(path):
    text = path.read_text(encoding="utf-8")
    assert text.count(r"\begin{tabular}") == text.count(r"\end{tabular}") == 1
    cols = len(re.search(r"\\begin\{tabular\}\{([a-z|]+)\}", text).group(1))
    for line in text.splitlines():
        if line.startswith("%") or "&" not in line:
            continue
        assert line.rstrip().endswith("\\\\"), f"row lost its break: {line}"
        if "multicolumn" not in line:
            assert line.count("&") + 1 == cols, f"wrong width: {line}"


@pytest.mark.parametrize("path", TABLES, ids=lambda p: p.name)
def test_table_carries_its_generator_and_no_float_of_its_own(path):
    text = path.read_text(encoding="utf-8")
    assert text.startswith("% Generated by scripts/revision_controls_tables.py")
    # The manuscript keeps the float, caption and label, as it does for every
    # other generated table, so the supplement can renumber without a rerun.
    for owned_by_the_manuscript in (r"\begin{table}", r"\caption", r"\label"):
        assert owned_by_the_manuscript not in text


def test_the_robust_table_scores_both_planned_contrasts_at_every_metric():
    text = TABLES[0].read_text(encoding="utf-8")
    for _key, heading, _stem in gen.METRICS:
        assert heading in text
    for _contrast, label, _stem in gen.CONTRASTS:
        assert label in text


def test_the_replay_table_has_a_row_for_every_configured_rule():
    text = TABLES[1].read_text(encoding="utf-8")
    for name, _struct, _scale in gen.REPLAY_ROWS:
        assert f"{name} &" in text
