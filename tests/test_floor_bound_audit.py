"""The floor-bound registry has to stay complete, and honest about its n.

``scripts/floor_bound_audit.py`` counts how many of the manuscript's exact-test
p-values sit on the smallest value their test can return. That count is quoted
in the paper, so the ways it can go quietly wrong are what this file watches.

It can go wrong in three directions and they need different checks.

A p can go missing. The audit's first version paired p-values with floors by
name, and the generators do not name them compatibly, so four sets were dropped
without a word and the printed count described one macro file rather than the
manuscript. ``test_no_p_value_in_a_covered_file_is_unaccounted_for`` is the
cure: every macro in a covered file whose value reads as a number in $[0, 1]$
must be registered as a p-value or excluded by name with a reason.

An n can be wrong. The floor is $2/2^{n}$, so an n off by one halves or doubles
it and moves a p on or off its floor without changing the p. The registry's n
is therefore checked against whatever the generator itself declares, which is
a sibling count macro in some files and a floor macro in others.

A p can be rendered too coarsely to compare. 0.03125 set to three decimals
reads 0.031, and beside an exact floor of 0.03125 a reader concludes the result
is near its floor rather than on it, which inverts what the number says. This
is the defect's first shape. It has two more. ``\\permPFloor`` rounded the
*floor* while its p-values stayed exact, which no check that inspects only
p-values can find; and in the same file both sides were later rounded alike, so
the pair agreed with each other and the file looked right from inside itself.
``test_a_p_on_its_floor_is_set_to_the_floors_precision`` compares against the
floor recomputed from n rather than against any rendered macro, which is the
only comparison all three shapes fail.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import floor_bound_audit as fba                                 # noqa: E402


@pytest.fixture(scope="module")
def rows():
    return fba.audit()


@pytest.fixture(scope="module")
def macros():
    return fba.read_macros()


# --- the registry itself ------------------------------------------------

def test_no_macro_is_registered_twice():
    seen = []
    for group in fba.REGISTRY:
        seen.extend((group.file, name) for name in group.members)
    duplicates = {pair for pair in seen if seen.count(pair) > 1}
    assert not duplicates, f"registered under two groups: {sorted(duplicates)}"


def test_no_macro_is_both_registered_and_excluded():
    registered = {(g.file, m) for g in fba.REGISTRY for m in g.members}
    excluded = {(e.file, m) for e in fba.EXCLUSIONS for m in e.members}
    both = registered & excluded
    assert not both, f"registered and excluded at once: {sorted(both)}"


def test_every_group_cites_what_establishes_its_n():
    """A registry entry a reader cannot check against the generator is an
    assertion, not a record."""
    for group in fba.REGISTRY:
        assert group.source.strip(), f"{group.file} group has no source"
        assert group.members, f"{group.file} group is empty"


def test_every_exclusion_gives_a_reason():
    for excluded in fba.EXCLUSIONS:
        assert excluded.reason.strip(), f"{excluded.file} exclusion is bare"
        assert excluded.members


def test_every_registered_macro_exists(rows):
    missing = [f"{r['file']}: \\{r['p']}" for r in rows
               if r["verdict"] == "MISSING"]
    assert not missing, (
        "registered but not defined, so the audit is counting a macro that "
        f"is not there: {missing}")


def test_every_registered_macro_reads_as_a_number(rows):
    bad = [f"{r['file']}: \\{r['p']}" for r in rows
           if r["verdict"] == "UNREADABLE"]
    assert not bad, bad


# --- the gate -----------------------------------------------------------

def test_no_p_value_in_a_covered_file_is_unaccounted_for():
    loose = fba.unregistered()
    assert not loose, (
        "a macro in a covered file is neither registered as a p-value nor "
        "excluded with a reason. If it is a p-value, add it to REGISTRY with "
        "the n its test runs over; if it is not, add it to EXCLUSIONS saying "
        f"what it is: {loose}")


def test_a_file_holding_a_registered_p_is_covered():
    assert set(fba.COVERED) == {g.file for g in fba.REGISTRY}


def test_the_gate_would_notice_a_new_p_value(macros, monkeypatch):
    """The gate is only worth its upkeep if it fires. Put a macro into a
    covered file's reading and check the complaint names it."""
    target = fba.COVERED[0]
    salted = {name: dict(found) for name, found in macros.items()}
    salted[target]["pBrandNewContrast"] = "0.015625"
    monkeypatch.setattr(fba, "read_macros", lambda: salted)
    assert any("pBrandNewContrast" in text for text in fba.unregistered())


# --- n, checked against what the generator says -------------------------

def test_summaries_groups_match_the_n_each_macro_declares(macros):
    """summaries.py emits \\n<base> beside every \\p<base>, so macros.tex
    states its own sample sizes and the registry can be held to them."""
    found = macros["macros.tex"]
    for group in fba.REGISTRY:
        if group.file != "macros.tex":
            continue
        for name in group.members:
            declared = fba.as_number(found[f"n{name[1:]}"])
            assert declared == group.n, (
                f"\\{name} is registered at n={group.n} but macros.tex "
                f"declares n={declared:g}")


def test_the_decomposition_n_matches_the_family_count_it_emits(macros):
    declared = fba.as_number(macros["macros_decomp.tex"]["decompFamilies"])
    registered = {g.n for g in fba.REGISTRY if g.file == "macros_decomp.tex"}
    assert registered == {int(declared)}


def test_registered_floors_agree_with_the_floors_their_files_declare(macros):
    """Where a generator emits a floor macro, the registry's n has to imply
    it. This is the check that would have caught an n off by one, which moves
    a p on or off its floor without changing the p."""
    declared = {
        ("macros_acquisition.tex", "acqScanPFloor", 7, 1),
        ("macros_acquisition.tex", "acqScanHolmFloor", 7, 2),
        ("macros_acquisition.tex", "acqScanExLatePFloor", 6, 1),
        ("macros_crossed.tex", "crossPFloor", 7, 1),
        ("macros_crossed.tex", "crossLegacyPFloor", 6, 1),
        ("macros_history_design.tex", "histFloor", 7, 1),
        ("macros_history_design.tex", "histHolmFloor", 7, 3),
        ("macros_history_design.tex", "histExLateFloor", 6, 1),
        ("macros_history_design.tex", "histExLateHolmFloor", 6, 3),
        ("macros_transferslope.tex", "slopePFloor", 7, 1),
        ("macros_gaindecomp.tex", "gainTotalFloor", 7, 1),
        ("macros_gaindecomp.tex", "gainTotalCellFloor", 14, 1),
        ("macros_permutation.tex", "permPFloor", 7, 1),
        ("macros_decomp.tex", "decompFloor", 7, 1),
    }
    for filename, name, n, holm in sorted(declared):
        value = fba.as_number(macros[filename][name])
        assert value is not None, f"\\{name} does not read as a number"
        assert value == pytest.approx(holm * 2.0 ** (1 - n), abs=1e-12), (
            f"\\{name} renders {macros[filename][name]}, which is not "
            f"{holm} times the floor at n={n}")


def test_generality_reads_its_n_from_the_generator():
    """The generality sweep is still landing, so its n moves from six to
    seven on its own. A literal in the registry would go stale the moment it
    does, and the entry defers to the macro the generator emits instead."""
    group = next(g for g in fba.REGISTRY
                 if g.file == "macros_generality.tex")
    assert isinstance(group.n, str) and group.n.startswith("floor:")
    resolved = fba.resolve_n(group, fba.read_macros()["macros_generality.tex"])
    assert resolved in fba.FAMILY_SIZES


# --- the precision rule -------------------------------------------------

def test_a_p_on_its_floor_is_set_to_the_floors_precision(rows):
    """A p equal to its floor is only visible as equal if it is written that
    way. This compares against the floor recomputed from n, never against a
    rendered floor macro, because a rounded floor and a p rounded to match it
    agree with each other while both differ from the arithmetic."""
    rounded = [f"{r['file']}: \\{r['p']} renders {r['raw']} for a floor of "
               f"{r['floor']:.13g}" for r in rows
               if r["verdict"] == "ON FLOOR" and not r.get("exactly")]
    assert not rounded, (
        "these sit exactly on their floor but are set too coarsely to show "
        "it, so a reader sees a gap that rounding invented: " +
        "; ".join(rounded))


def test_no_p_is_too_coarse_to_place_against_its_floor(rows):
    ambiguous = [f"{r['file']}: \\{r['p']} = {r['raw']}" for r in rows
                 if r["verdict"] == "AMBIGUOUS"]
    assert not ambiguous, ambiguous


def test_a_rounded_floor_is_caught_even_when_its_p_values_match_it(macros,
                                                                   monkeypatch):
    """The shape that defeated the first version of this audit: round both
    sides of the comparison and the file agrees with itself. Rounding the
    permutation floor and its p-values together has to still be caught."""
    salted = {name: dict(found) for name, found in macros.items()}
    perm = salted["macros_permutation.tex"]
    perm["permPFloor"] = "$0.016$"
    for name, raw in list(perm.items()):
        if raw == "$0.015625$":
            perm[name] = "$0.016$"
    monkeypatch.setattr(fba, "read_macros", lambda: salted)
    complaints = fba.problems()
    assert any("permPMtUniform" in text for text in complaints), (
        "a p rounded onto a floor rounded to match it went unreported")


# --- what the generator writes -----------------------------------------

def test_the_counts_are_emitted_as_macros():
    fba.main()
    text = (ROOT / "report" / "generated" / "macros_floorbound.tex").read_text(
        encoding="utf-8")
    for name in ("floorBoundTotal", "floorBoundOnFloor", "floorBoundAbove",
                 "floorBoundSmallestN", "floorBoundLargestN"):
        assert f"\\newcommand{{\\{name}}}" in text


def test_the_counts_add_up(rows):
    family = [r for r in rows if r["n"] in fba.FAMILY_SIZES
              and r["verdict"] in ("ON FLOOR", "ABOVE", "OFF GRID")
              and not r["restates"]]
    buckets = [len([r for r in family if r["verdict"] == v])
               for v in ("ON FLOOR", "ABOVE", "OFF GRID")]
    assert sum(buckets) == len(family)


def test_a_restated_test_is_counted_once(rows, macros):
    """summaries.py and family_inference_audit.py both report the uniform
    history contrast, so counting macros would count those tests twice. Each
    pair has to agree on the number as well as on the name, or they are not
    the same test and the registry is wrong to collapse them."""
    assert fba.DUPLICATES, "the registry no longer records any restatement"
    for (fileA, nameA), (fileB, nameB) in fba.DUPLICATES.items():
        a = fba.as_number(macros[fileA][nameA])
        b = fba.as_number(macros[fileB][nameB])
        # The coarser rendering is the one with fewer decimals, and it sets
        # how closely the two can be expected to agree.
        coarser = min(fba.decimals(macros[fileA][nameA]),
                      fba.decimals(macros[fileB][nameB]))
        assert abs(a - b) <= 0.5 * 10 ** -coarser + 1e-12, (
            f"\\{nameA} reads {a} and \\{nameB} reads {b}; the registry "
            "treats them as one test but they do not agree")
    counted = [r for r in rows if r["n"] in fba.FAMILY_SIZES
               and r["verdict"] in ("ON FLOOR", "ABOVE", "OFF GRID")]
    assert len([r for r in counted if r["restates"]]) == len(fba.DUPLICATES)


def test_no_verdict_is_emitted_as_a_bare_yes_or_no():
    """A macro whose whole value is yes or no states a conclusion without its
    cause, and flips when n changes while the evidence does not. The counts
    and the n range go in the sentence instead."""
    fba.main()
    text = (ROOT / "report" / "generated" / "macros_floorbound.tex").read_text(
        encoding="utf-8")
    offenders = [line for line in text.splitlines()
                 if line.strip().endswith(("}{yes}", "}{no}"))]
    assert not offenders, offenders


def test_the_permutation_table_claim_is_gated(macros):
    """The supplement says the null-comparison table's rows sit on the floor
    where the families all point one way and above it where they do not.

    That is a universal over the table's rows, and the universal this paper
    had to retract was unguarded in exactly this way, so it is held to the
    counts the generator emits. The cross-check against the per-row sign
    counts matters as much as the equality: without it the gate would only
    show that the generator agrees with itself.

    Unanimity is agreement in sign in either direction. Two rows read 0/7 and
    sit on the floor, so counting only the 7/7 rows would find five where the
    sentence means seven, and the gate would pass while checking less than
    the prose claims.
    """
    perm = macros["macros_permutation.tex"]
    unanimous = int(fba.as_number(perm["permUnanimousRows"]))
    split = int(fba.as_number(perm["permSplitRows"]))
    assert unanimous and split, "the table has lost one of its two halves"
    assert int(fba.as_number(perm["permUnanimousAtFloor"])) == unanimous, (
        "a row whose families all point one way is no longer on the floor, "
        "so the supplement's sentence is now false")
    assert int(fba.as_number(perm["permSplitAboveFloor"])) == split, (
        "a split row has landed on the floor, so the sentence is now false")

    from_signs = 0
    for name, raw in perm.items():
        if not name.startswith("permPos"):
            continue
        positive, _, total = raw.partition("/")
        if int(positive) in (0, int(total)):
            from_signs += 1
    assert from_signs == unanimous, (
        f"the generator counts {unanimous} unanimous rows but the sign "
        f"counts beside them show {from_signs}")


def test_a_row_outside_the_family_sizes_stays_out_of_the_headline(rows):
    """The headline counts tests over six or seven families. Anything else the
    registry holds, at the cell level or over whole campaigns, is audited and
    reported apart. Where the floor is finer than the p's last printed place
    the question stops meaning anything at all, and those say so."""
    for row in rows:
        if row["n"] in fba.FAMILY_SIZES:
            continue
        assert row["verdict"] in ("UNRESOLVABLE", "ON FLOOR", "ABOVE",
                                  "OFF GRID"), row
        if row["n"] is not None and row["n"] > 25:
            assert row["verdict"] == "UNRESOLVABLE", row


def test_a_t_test_p_is_not_registered_as_an_exact_one():
    """The campaign-level block sat in the registry as sixteen exact tests at
    n=128 because the \\n macros beside them declare the campaign size. The
    generator had been saying otherwise: it gives those records a paired
    t-test, which has no 2/2**n floor. The names below are excluded now, and
    the premise is pinned to the line that establishes it, so an exclusion
    cannot outlive the reason for it."""
    source = (ROOT / "scripts" / "summaries.py").read_text(encoding="utf-8")
    assert 'p = p_t if test.startswith("paired t-test") else p_rank' in source
    assert "exact_test and not test.startswith" in source

    registered = {m for g in fba.REGISTRY for m in g.members}
    excluded = {m for e in fba.EXCLUSIONS for m in e.members}
    for name in ("pNullJakMtRand", "pNullCypPooledReal", "pMechJakMt",
                 "pMechCypMtRZero", "pScaleMatchedJak", "pScaleMatchedCyp",
                 "pScaleSweepBestCyp"):
        assert name not in registered, f"\\{name} is a t-test, not an exact one"
        assert name in excluded, f"\\{name} would slip past the gate"


def _records_with_zeros_and_ties():
    """Every recorded test that reports how many zeros and ties it saw.

    Found by shape rather than by schema. Six results files carry these and
    they nest differently; keying on the two field names costs nothing and
    does not tie this test to five JSON layouts owned by other people.
    """
    import json

    def walk(obj):
        if isinstance(obj, dict):
            if "zeros" in obj and "ties" in obj:
                yield obj
            for value in obj.values():
                yield from walk(value)
        elif isinstance(obj, list):
            for value in obj:
                yield from walk(value)

    found = []
    for path in sorted((ROOT / "results").rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        for record in walk(data):
            found.append((path, record))
    return found


def test_no_exact_test_in_the_corpus_has_a_zero_difference():
    """The supplement says the off-grid p-values fell back to the normal
    approximation because of ties. That is true today, and it is true by
    instance rather than by rule: every generator falls back when
    ``zeros or ties``, so one zero difference anywhere would take a test off
    the grid with no tie involved, ``\\floorBoundApprox`` would update itself,
    and the sentence would go on saying ties with nothing going red.

    The corpus splits cleanly. Every record carrying a nonzero zero count is
    a paired t-test over 128 campaigns, which has no floor and is excluded
    from the register for that reason; every signed-rank record has none. So
    the sentence rests on a property that can be asserted, and the day this
    fails is the day it needs rewriting rather than the day a reader finds it.
    """
    records = _records_with_zeros_and_ties()
    # Without this the test passes loudly on an empty corpus, which is the
    # failure the file-level gate exists to prevent one level up.
    assert len(records) >= 80, (
        f"only {len(records)} records report zeros and ties; this test has "
        "lost its corpus rather than passed")

    offenders = [
        (path.name, record) for path, record in records
        if record["zeros"] and not str(record.get("test", "")).startswith(
            "paired t-test")]
    assert not offenders, (
        "a test with no t-test behind it recorded a zero difference, so a "
        "fallback can now happen without ties and the supplement sentence "
        f"attributing it to ties is no longer sound: {offenders[:3]}")


def test_the_off_grid_count_counts_values_and_not_tests(rows):
    """``\\floorBoundApprox`` counts macros that miss the grid. Two of them
    miss it only because they are Holm multiples of another that does, so the
    number of distinct tests that fell back is smaller. The supplement says
    "fall off the grid", which is the count this emits. Asserted here so that
    a later rephrasing into "tests" has to come past a red test."""
    off = [r for r in rows if r["verdict"] == "OFF GRID"]
    by_file = {}
    for row in off:
        by_file.setdefault(row["file"], []).append(row)

    derived = 0
    for group in by_file.values():
        bases = [fba.as_number(r["raw"]) for r in group if r["holm"] == 1]
        for row in group:
            if row["holm"] == 1:
                continue
            value = fba.as_number(row["raw"])
            if any(abs(value - row["holm"] * b) <= 5e-4 for b in bases):
                derived += 1

    assert derived, (
        "no off-grid value is a Holm multiple of another; if that is now "
        "true the distinction this test records has gone and the docstring "
        "should go with it")
    assert derived < len(off)


def test_every_generated_file_is_reached_or_excused():
    """The per-macro gate asks its question only of files a registry entry
    names, so until this ran, a generated file nobody had registered was read
    and skipped without a word. Two were in that position. The list comes from
    disk rather than from the registry, because a check whose scope is set by
    the thing it checks cannot report its own blind spot."""
    loose = fba.unclassified_files()
    assert not loose, (
        "no registry entry names these and FILES_WITHOUT_P does not say what "
        f"they hold instead: {', '.join(loose)}")


def test_no_file_is_excused_that_is_no_longer_there():
    """An excuse that outlives its file is a claim about nothing, and it makes
    the coverage count read higher than the audit's reach."""
    present = set(fba.generated_files())
    stale = sorted(set(fba.FILES_WITHOUT_P) - present)
    assert not stale, f"FILES_WITHOUT_P excuses files that are gone: {stale}"


def test_the_coverage_counts_account_for_every_file():
    """Emitted as three numbers rather than two, so the pair cannot be read as
    a shortfall. Files carrying a value the gate would ask about split into
    those a registry entry names and those excused by name.

    Read from the written file rather than from the fixture, which drops the
    audit's own output so that the gate never inspects what it just wrote.
    """
    fba.main()
    text = (ROOT / "report" / "generated" / "macros_floorbound.tex").read_text(
        encoding="utf-8")
    emitted = dict(fba._DEF.findall(text))
    candidates = set(fba.files_with_candidates())
    unexamined = candidates - set(fba.COVERED)

    assert int(emitted["floorBoundFilesWithNumbers"]) == len(candidates)
    assert int(emitted["floorBoundFilesRegistered"]) == len(fba.COVERED)
    assert int(emitted["floorBoundFilesNoTest"]) == len(unexamined)
    assert unexamined <= set(fba.FILES_WITHOUT_P), sorted(unexamined)


def test_the_holm_size_matches_what_its_generator_declares(macros):
    """The registry reads this one rather than fixing it, so the two cannot
    drift. A group adjusting over a family larger than it declares would put
    its adjusted p below the floor the pair can reach, which is the one
    disagreement the arithmetic can see."""
    declared = int(fba.as_number(
        macros["macros_acqdecomp.tex"]["ruleGainHolmSize"]))
    holms = {g.holm for g in fba.REGISTRY
             if g.file == "macros_acqdecomp.tex" and g.holm != 1}
    assert holms == {"count:ruleGainHolmSize"}
    assert declared == 3


def test_the_off_grid_verdicts_agree_with_the_generator(rows, macros):
    """An independent opinion on the same question. The decomposition declares
    per contrast whether scipy returned an exact p or fell back to the normal
    approximation; this audit never reads that and decides from the printed
    value alone. The two must reach the same answer."""
    acq = macros["macros_acqdecomp.tex"]
    verdicts = {r["p"]: r["verdict"] for r in rows
                if r["file"] == "macros_acqdecomp.tex"}
    for stem in ("ruleGainDelta", "ruleGainStl", "ruleGainMt",
                 "ruleGainDeltaAllFam", "ruleGainStlAllFam",
                 "ruleGainMtAllFam"):
        exact = acq[f"{stem}Exact"].strip()
        verdict = verdicts[f"{stem}P"]
        if exact == "no":
            assert verdict == "OFF GRID", (
                f"\\{stem}P is declared inexact but lands on the grid")
        else:
            assert verdict in ("ON FLOOR", "ABOVE"), (
                f"\\{stem}P is declared exact but is off the grid")


# --- the arithmetic the classification rests on -------------------------

def test_multiples_identifies_a_value_on_its_floor():
    assert fba.multiples(0.015625, 0.015625, 6) == [1]


def test_multiples_identifies_a_value_above_its_floor():
    assert fba.multiples(0.078125, 0.015625, 6) == [5]


def test_multiples_rejects_a_value_off_the_grid():
    """0.034 is not a multiple of 1/64, which is how a normal-approximation
    fallback announces itself."""
    assert fba.multiples(0.034, 0.015625, 3) == []


def test_multiples_reports_a_value_printed_too_coarsely():
    """At one decimal the interval around 0.1 swallows several grid points,
    and the honest answer is that the rendering cannot say which."""
    assert len(fba.multiples(0.1, 0.015625, 1)) > 1


def test_a_rounded_p_still_resolves_to_its_floor():
    """0.016 at three decimals can only be the floor at seven families: the
    next grid point is 0.03125, far outside the rounding interval."""
    assert fba.multiples(0.016, 0.015625, 3) == [1]


def test_implied_n_inverts_the_floor():
    for n in (6, 7, 14):
        assert fba.implied_n(2.0 ** (1 - n)) == n
