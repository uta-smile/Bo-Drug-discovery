"""Recall differences must stay on the 1/k grid, and every p must name its test.

These two generators compare top-k recall between two model arms. Recall is a
count of hits divided by k, so it lives on a grid of 1/k and two campaigns can
tie EXACTLY. That matters far more than it sounds: the house convention runs an
exact signed-rank test only when there are no zeros and no ties, and falls back
to a normal approximation with continuity correction otherwise. Whether a tie
exists therefore decides which test is run, and the two tests disagree.

Both generators used to subtract the stored recall FRACTIONS in floating point.
On the real sweep that put the quantile-threshold against expected-improvement
contrast at cathepsin = -1.8359374999999998 where the exact value is -235/128 =
-1.8359375. DPP sits at exactly +235/128. In exact arithmetic the two
magnitudes are equal, there is one tie, and the correct p is 0.074 from the
normal approximation. In floating point ``np.unique`` saw six distinct
magnitudes, the exact branch was taken, and the generator published 0.0625.

The same defect put the greedy row of the withheld-history scan at 0.015625,
which is exactly its signed-rank floor, when the correct value is 0.022 from
the approximation and sits off the floor entirely. A p on its floor is a number
this project reads as self-evidencing, so that one was the more dangerous of
the two.

The tests below pin the shape rather than the two instances. A new p-value
added to either generator without a method macro beside it fails here, and so
does any return to float recall subtraction.
"""

from __future__ import annotations

import importlib.util
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
GENERATED = ROOT / "report" / "generated"

GENERATORS = ("generality_acquisition_table.py", "acquisition_scan_table.py")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name[:-3], SCRIPTS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module", params=GENERATORS)
def generator(request):
    return _load(request.param)


def _artefact(k: int, mt_hits, stl_hits) -> dict:
    """An artefact carrying recall as the fractions the campaigns store."""
    return {
        "k": k,
        "family": "synthetic",
        "budget": 1,
        "arms": {
            "mt": {"recall": [h / k for h in mt_hits]},
            "stl": {"recall": [h / k for h in stl_hits]},
        },
    }


# --------------------------------------------------------------- the grid


def test_a_recall_difference_lands_exactly_on_the_grid(generator):
    """0.6 - 0.5 is not 0.1 in binary, and the generator must not care.

    Subtracting the stored fractions gives 0.09999999999999998, so the
    difference in points is 9.999999999999998 rather than 10. Every value
    this returns has to be an exact multiple of 100/k or a downstream tie
    is decided by rounding error.
    """
    art = _artefact(10, [6, 8, 5, 10, 3], [5, 7, 4, 9, 0])
    out = generator.recall_points(art)
    step = 100.0 / 10
    for v in out:
        assert v % step == 0.0, f"{v!r} is off the {step} grid"
    assert list(out) == [10.0, 10.0, 10.0, 10.0, 30.0]


def test_two_campaigns_that_tie_produce_an_exact_zero(generator):
    """A tie has to read as 0.0 and not as 1e-17."""
    art = _artefact(10, [3, 7], [3, 7])
    out = generator.recall_points(art)
    assert list(out) == [0.0, 0.0]
    assert all(v == 0 for v in out)


def test_opposite_differences_have_identical_magnitude(generator):
    """The cathepsin and DPP case, in miniature.

    Equal and opposite differences must compare equal under abs(), because
    that comparison is what the tie detector runs.
    """
    art = _artefact(10, [7, 3], [3, 7])
    a, b = generator.recall_points(art)
    assert a == -b
    assert abs(a) == abs(b)


def test_recall_off_the_grid_raises_rather_than_rounding(generator):
    """An artefact that cannot be a hit count is an error, not a rounding job.

    Rounding it away would invent a tie or destroy one, which is the whole
    failure this module exists to prevent, so it has to be loud.
    """
    art = _artefact(10, [6, 8], [5, 7])
    art["arms"]["mt"]["recall"] = [0.61, 0.8]
    with pytest.raises(ValueError, match="off the 1/10 grid"):
        generator.recall_points(art)


def test_the_cell_mean_of_thirty_two_repeats_is_still_exact(generator):
    """At k=10 and 32 repeats a cell mean is an integer multiple of 5/16.

    That is a dyadic rational, so it is exactly representable and the family
    means and their differences stay exact too. This is the property the
    whole chain rests on, so it is asserted rather than assumed.
    """
    rng = np.random.default_rng(0)
    mt = rng.integers(0, 11, 32)
    stl = rng.integers(0, 11, 32)
    mean = float(generator.recall_points(_artefact(10, mt, stl)).mean())
    exact = Fraction(int((mt - stl).sum()), 32) * Fraction(100, 10)
    assert Fraction(mean) == exact


# ------------------------------------------------- the test that was chosen


def test_a_tie_in_magnitude_routes_to_the_normal_approximation(generator):
    """The branch rule itself, on the real family values.

    These are the exact threshold-minus-EI family values. Cathepsin and DPP
    are equal in magnitude, so there is one tie and the exact distribution
    does not apply.
    """
    exact = [float(Fraction(-235, 128)), float(Fraction(805, 128)),
             float(Fraction(235, 128)), float(Fraction(45, 16)),
             5.0, float(Fraction(65, 16))]
    s = generator.summarize(exact)
    assert "normal approximation" in s["p_method"]
    assert "1 ties" in s["p_method"]
    assert s["p"] == pytest.approx(0.0739374, rel=1e-5)


def test_the_float_value_would_have_taken_the_other_branch(generator):
    """Proof the defect was real and not a theory about floating point.

    The single perturbed magnitude is enough to hide the tie, and the p it
    produces is a different number reached by a different test.
    """
    perturbed = [-1.8359374999999998, float(Fraction(805, 128)),
                 float(Fraction(235, 128)), float(Fraction(45, 16)),
                 5.0, float(Fraction(65, 16))]
    s = generator.summarize(perturbed)
    assert s["p_method"] == "exact"
    assert s["p"] == pytest.approx(0.0625)


# ----------------------------------------------------- every p names itself


@pytest.mark.parametrize("name", GENERATORS)
def test_every_emitted_p_has_a_method_emitted_beside_it(name):
    """The shape, not the instances.

    Catches a p-value added later with no method macro, which is how a
    normal-approximation number gets quoted in prose as though it were
    exact. Matches on the source rather than the output so a rule that has
    not run yet is still covered.
    """
    lines = (SCRIPTS / name).read_text(encoding="utf-8").splitlines()
    emits_p = re.compile(r'add\(\s*f?"([A-Za-z{}]*P[A-Za-z{}]*)"\s*,\s*fmt_p\(')
    missing = []
    for i, line in enumerate(lines):
        m = emits_p.search(line)
        if not m:
            continue
        macro = m.group(1)
        window = "\n".join(lines[i:i + 3])
        if "PMethod" not in window and "PMinMethod" not in window:
            missing.append(f"{name}:{i + 1} {macro}")
    assert not missing, (
        "a p-value is emitted with no method macro within two lines of it:\n  "
        + "\n  ".join(missing))


@pytest.mark.parametrize("stem", ("macros_generality", "macros_acquisition"))
def test_no_generated_p_claims_to_be_exact_when_it_is_not(stem):
    """Cross-check the macro layer against the results it came from."""
    text = (GENERATED / f"{stem}.tex").read_text(encoding="utf-8")
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", text))
    methods = {k: v for k, v in macros.items() if "PMethod" in k}
    assert methods, f"{stem}.tex emits no method macro at all"
    for name, value in methods.items():
        assert value == "exact" or value.startswith("normal approximation"), (
            f"\\{name} is {value!r}, which is neither branch the convention "
            "allows")


def test_the_two_corrected_values_stay_corrected():
    """A guard on the two numbers the defect actually moved.

    Written as an inequality against the wrong value rather than as equality
    with the right one, so it keeps biting when the seventh family lands and
    both numbers legitimately change.
    """
    gen = (GENERATED / "macros_generality.tex").read_text(encoding="utf-8")
    scan = (GENERATED / "macros_acquisition.tex").read_text(encoding="utf-8")
    assert r"\newcommand{\genAcqVsEiPThreshold}{0.0625}" not in gen, (
        "the threshold contrast is back on the exact branch; the float "
        "recall subtraction has returned")
    assert r"\newcommand{\acqScanPGreedy}{0.015625}" not in scan, (
        "greedy is back on its signed-rank floor, which it reaches only "
        "when a real tie is hidden by floating point")
    assert r"\newcommand{\genAcqVsEiPMethodThreshold}{normal approximation" in gen
    assert r"\newcommand{\acqScanPMethodGreedy}{normal approximation" in scan


def test_the_results_json_agrees_with_the_macro_layer():
    """Both halves come from one run, so a disagreement means a stale file."""
    scan = json.loads((ROOT / "results" / "acquisition_scan.json").read_text())
    methods = {r["rule"]: r["family"]["p_method"] for r in scan["records"]}
    assert methods["greedy"].startswith("normal approximation")
    assert methods["ei"] == "exact"
