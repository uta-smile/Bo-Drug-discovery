"""The S8.2 generator, and the floor it exists to keep visible.

``scripts/history_design_contrasts.py`` replaces a hand-typed subsection whose
own prose named its sample size: an enumeration over $2^n$ family sign flips,
where $n$ is the family count. Left at $2^6$ beside a seven-family mean it
misstates the test; retyped as $2^7$ without a re-run it claims one that never
happened. Both failures are invisible in a built PDF.

The anchor test here is the published six-family reproduction. Every value the
submitted supplement printed has to come back exactly when the generator is
restricted to the families that submission covered. That is what licenses the
seven-family numbers printed beside them, and it is an anchor the generator
cannot be tuned against, because those values were fixed before it existed.

Nothing here asserts a seven-family value. Those are results, and a test that
pinned them would turn a measurement into a target. What is asserted about
seven families is structural: that the floor matches the family count, that no
p falls below it, and that the two family sets differ by exactly one family.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "history_design_contrasts",
    ROOT / "scripts" / "history_design_contrasts.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

SOURCE = (ROOT / "scripts" / "history_design_contrasts.py").read_text(
    encoding="utf-8")
MACROS = ROOT / "report" / "generated" / "macros_history_design.tex"
TABLE = ROOT / "report" / "generated" / "table_history_design.tex"

#: Exactly as report/revision_controls.tex printed them at six families.
PUBLISHED = {
    ("q0", "mt"): {"mean": "$+3.40$", "ci": "$[+1.24,+5.55]$",
                   "loo": "+2.73 to +3.84"},
    ("q1", "mt"): {"mean": "$+5.95$", "ci": "$[+0.42,+11.49]$",
                   "loo": "+4.16 to +7.03"},
    ("q0", "pooled"): {"mean": "$+21.88$"},
    ("q1", "pooled"): {"mean": "$+16.50$"},
}
PUBLISHED_HOLM = "0.09375"


def macros_of(path):
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}",
                           path.read_text(encoding="utf-8")))


def stem(prefix, condition, arm):
    return prefix + gen.CONDITIONS[condition][1] + gen.ARM_NAMES[arm][1]


# ---------------------------------------------------------------------------
# the anchor: the submitted numbers come back

@pytest.mark.parametrize("key", sorted(PUBLISHED), ids=lambda k: "_".join(k))
def test_six_family_values_reproduce_the_submitted_supplement(key):
    condition, arm = key
    macros = macros_of(MACROS)
    base = stem("histExLate", condition, arm)
    expected = PUBLISHED[key]
    assert macros[base] == expected["mean"]
    if "ci" in expected:
        assert macros[base + "Ci"] == expected["ci"]
    if "loo" in expected:
        assert macros[base + "Loo"] == expected["loo"]


def test_the_submitted_adjusted_p_reproduces():
    macros = macros_of(MACROS)
    for condition, arm in PUBLISHED:
        assert macros[stem("histExLate", condition, arm) + "Holm"] \
            == PUBLISHED_HOLM


# ---------------------------------------------------------------------------
# the floor is a property of n, not a constant

def test_the_floor_follows_the_family_count():
    macros = macros_of(MACROS)
    for prefix in ("hist", "histExLate"):
        n = int(macros[f"{prefix}Families"])
        assert float(macros[f"{prefix}Floor"]) == pytest.approx(2 / 2 ** n)
        assert float(macros[f"{prefix}HolmFloor"]) == pytest.approx(
            min(1.0, int(macros["histContrasts"]) * 2 / 2 ** n))


def test_the_two_family_sets_differ_by_one_family():
    macros = macros_of(MACROS)
    assert int(macros["histFamilies"]) - int(macros["histExLateFamilies"]) == 1
    assert macros["histExLateFamily"]


def test_no_p_value_falls_below_its_floor():
    """An exact sign-flip test cannot return less than $2/2^n$. A p below it
    means the enumeration ran over a different n than the macros report."""
    macros = macros_of(MACROS)
    for prefix in ("hist", "histExLate"):
        floor = float(macros[f"{prefix}Floor"])
        holm_floor = float(macros[f"{prefix}HolmFloor"])
        for condition in gen.CONDITIONS:
            for arm in gen.ARM_NAMES:
                base = stem(prefix, condition, arm)
                if base not in macros:
                    continue
                assert float(macros[base + "P"]) >= floor - 1e-12
                assert float(macros[base + "Holm"]) >= holm_floor - 1e-12


def test_the_adjusted_p_improvement_is_the_floor_moving():
    """The whole reason S8.2 is regenerated rather than labelled legacy. Any
    contrast sitting on the floor at both sizes reports a smaller adjusted p
    at seven families with no change in evidence, so the macros must make both
    floors available for the prose to say so."""
    macros = macros_of(MACROS)
    assert float(macros["histHolmFloor"]) < float(macros["histExLateHolmFloor"])


# ---------------------------------------------------------------------------
# derived, not typed

def test_the_contrast_arms_come_from_the_analysis_module():
    import revision_stats as rs
    assert set(gen.comparison_arms()) == set(rs.ARMS) - {gen.REFERENCE}
    assert int(macros_of(MACROS)["histContrasts"]) == len(gen.comparison_arms())


def test_an_unregistered_arm_is_refused_rather_than_dropped(monkeypatch):
    """A new arm in the analysis module must not shrink the Holm family in
    silence: that would loosen every adjusted p without a visible cause."""
    import revision_stats as rs
    monkeypatch.setattr(rs, "ARMS", rs.ARMS + ("brand_new_arm",))
    with pytest.raises(SystemExit, match="no name for"):
        gen.comparison_arms()


def test_an_unregistered_response_condition_is_refused(monkeypatch, tmp_path):
    sweep = tmp_path / "family_sweep"
    sweep.mkdir()
    (sweep / "fam_alpha_uniform_q7.json").write_text("{}", encoding="utf-8")
    import revision_stats as rs
    monkeypatch.setattr(rs, "SWEEP", sweep)
    with pytest.raises(SystemExit, match="cannot name"):
        gen.conditions(["alpha"])


def test_an_empty_sweep_is_refused(monkeypatch, tmp_path):
    sweep = tmp_path / "family_sweep"
    sweep.mkdir()
    import revision_stats as rs
    monkeypatch.setattr(rs, "SWEEP", sweep)
    with pytest.raises(SystemExit, match="no family sweep cells"):
        gen.conditions([])


def test_the_script_names_no_family_list():
    """One late family is named, for the side-by-side comparison, exactly as
    the acquisition generator names it. A second name would be a list."""
    named = [f for f in ("cathepsin", "cyp", "dpp", "hdac", "jak", "mmp",
                         "pi3k") if f in SOURCE.lower()]
    assert named == [gen.LATE_FAMILY], f"the script names {named}"


def test_the_script_hard_codes_no_family_count():
    body = "\n".join(line for line in SOURCE.splitlines()
                     if not line.strip().startswith("#"))
    for literal in (" == 6", " == 7", "range(6)", "range(7)"):
        assert literal not in body


# ---------------------------------------------------------------------------
# macro names TeX will accept

def test_every_macro_name_is_a_legal_control_sequence():
    declared = re.findall(r"\\newcommand\{\\([^}]+)\}",
                          MACROS.read_text(encoding="utf-8"))
    assert declared
    assert [n for n in declared if not n.isalpha()] == []


def test_macro_names_are_unique_and_prefixed():
    declared = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}",
                          MACROS.read_text(encoding="utf-8"))
    assert len(declared) == len(set(declared))
    assert all(n.startswith("hist") for n in declared)


def test_a_p_on_the_floor_is_not_rounded_into_looking_different():
    """Three decimals turn 0.046875 into 0.047, which reads as a number near
    the floor rather than the floor itself."""
    assert gen.fmt_p(0.046875) == "0.046875"
    assert gen.fmt_p(0.09375) == "0.09375"
    assert gen.fmt_p(1.0) == "1"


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
        assert line.count("&") + 1 == cols, f"wrong width: {line}"


def test_table_carries_no_float_of_its_own():
    text = TABLE.read_text(encoding="utf-8")
    assert text.startswith("% Generated by scripts/history_design_contrasts.py")
    for owned in (r"\begin{table}", r"\caption", r"\label"):
        assert owned not in text


def test_the_table_has_a_row_for_every_contrast_in_every_condition():
    text = TABLE.read_text(encoding="utf-8")
    rows = [l for l in text.splitlines() if "&" in l and "Basis" in l]
    assert len(rows) == len(gen.CONDITIONS) * len(gen.comparison_arms())


def test_rerunning_changes_nothing():
    before = (TABLE.read_bytes(), MACROS.read_bytes())
    gen.main()
    assert (TABLE.read_bytes(), MACROS.read_bytes()) == before
