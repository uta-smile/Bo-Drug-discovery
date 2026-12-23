"""Structural guards on the auxiliary-count sweep and what it is allowed to say.

Two kinds of thing are checked here, and neither is about a measured value.

The first is completeness. The family is the statistical unit, so a family
measured over part of its grid cannot stand beside one measured over all of
it. This matters because ``summarize_auxiliary_count.py`` is a stage of
``scripts/regenerate_report.py``: a rebuild launched while the sweep is still
running would otherwise average whatever cells had reached disk and print the
result as though the sweep had finished. Running on fewer families is a
different thing and stays allowed, because the count is declared in
``\\auxFamilies`` and travels with every number taken from the file.

The second is what the generator may emit. A share of one noisy estimate in
another is not reportable when the denominator's interval includes zero, and
the two share macros that once existed were removed for that reason. A rule
that lives only in a review comment is one edit from gone, so it lives here.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_auxiliary_count as sac

SOURCE = (ROOT / "scripts" / "summarize_auxiliary_count.py").read_text(
    encoding="utf-8")
EMITTED = ROOT / "report" / "generated" / "macros_auxcount.tex"


def grid(targets: int, repeats: int) -> list[dict]:
    return [{"target_index": t, "repeat": r}
            for t in range(targets) for r in range(repeats)]


def test_a_complete_sweep_is_accepted() -> None:
    sac.require_complete({"cyp": grid(4, 3), "jak": grid(4, 3)})


def test_fewer_families_stays_allowed() -> None:
    """The count is declared, so a smaller set is a smaller result, not a bug."""
    sac.require_complete({"cyp": grid(4, 3)})


def test_a_hole_in_a_family_is_refused() -> None:
    holed = [c for c in grid(4, 3) if (c["target_index"], c["repeat"]) != (2, 1)]
    with pytest.raises(SystemExit, match="has not finished|worker died"):
        sac.require_complete({"cyp": holed, "jak": grid(4, 3)})


def test_a_family_part_way_through_its_targets_is_refused() -> None:
    """The live case: one target complete is a rectangle on its own."""
    with pytest.raises(SystemExit, match="different target counts"):
        sac.require_complete({"cyp": grid(4, 32), "jak": grid(1, 32)})


def test_unequal_repeat_counts_are_refused() -> None:
    with pytest.raises(SystemExit, match="different repeat counts"):
        sac.require_complete({"cyp": grid(4, 32), "jak": grid(4, 12)})


def test_no_macro_reports_a_share() -> None:
    """A ratio of two point estimates reaches no macro, by construction."""
    emitted = re.findall(r'mac\(\s*f?"([A-Za-z{}\w]*)"', SOURCE)
    assert not [n for n in emitted if n.endswith("Share")], (
        "a share of g(3) is a ratio of two noisy estimates whose denominator "
        "is not known to be nonzero, and the least-coupled interval includes "
        "zero. State the contrast and its interval instead. The raw "
        "percentages stay in results/auxiliary_count.json under "
        "share_of_g3_not_quotable, with the reason beside them")
    if EMITTED.is_file():
        assert "Share" not in EMITTED.read_text(encoding="utf-8")


def test_both_coupling_arms_carry_an_interval() -> None:
    """The least-coupled arm's straddle of zero travels with its estimate."""
    if not EMITTED.is_file():
        pytest.skip("macros_auxcount.tex is absent; run the summariser")
    text = EMITTED.read_text(encoding="utf-8")
    for arm in ("MostCoupled", "LeastCoupled"):
        assert f"\\newcommand{{\\aux{arm}}}" in text
        assert f"\\newcommand{{\\aux{arm}Ci}}" in text, (
            f"\\aux{arm} without \\aux{arm}Ci lets a point estimate be "
            "quoted with nothing saying whether it clears zero")


def test_the_falsification_threshold_is_the_pre_registered_one() -> None:
    """Fixed in the sweep's docstring before any cell ran."""
    assert sac.FALSIFY_POINTS == 2.0


def test_the_floor_is_declared_so_the_audit_can_read_it() -> None:
    """floor_bound_audit resolves n from the generator rather than a literal."""
    assert 'mac("PFloor"' in SOURCE
    assert 'mac("Families"' in SOURCE
