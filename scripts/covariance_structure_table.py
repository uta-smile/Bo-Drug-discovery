"""Full sequential campaigns under a flexible, signed task covariance.

    python scripts/covariance_structure_table.py

This is the answer to Reviewer 2, who asked whether the findings "remain
consistent under a more flexible task covariance matrix". The ``mt`` arm ties
every pair of targets to one shared, nonnegative correlation
``B = (1-r)I + r11'``. The ``mt_free`` arm lifts both halves of that
restriction: each pair is fitted separately and may come out negative, subject
only to positive semidefiniteness. Same model, same molecules, same histories,
same seeds, same acquisition rule; the arms differ in which task covariances
the fit may choose from and in nothing else, so a difference between them is
attributable to the restriction.

WHY THIS AND NOT S8.3. The supplement already relaxes the covariance on one
frozen posterior and scores a single batch from it. That answers what the
relaxation does to the next decision. It cannot answer what it does to a
campaign, because a campaign feeds each batch back into the next fit, and an
arm that is slightly worse per decision can compound or self-correct over
twenty rounds. ``experiments/07_generality.sh`` runs the sequential version on
every family and this reads what it writes.

THREE CONTRASTS, AND ONLY TWO OF THEM ARE NEW. ``mt - stl`` is the published
multitask gain, reproduced here so the other two are read against it inside
one sweep rather than across two. ``mt_free - stl`` asks whether that gain
survives the relaxation. ``mt_free - mt`` asks what the relaxation costs.
Only the latter two are confirmatory and only they enter the Holm adjustment;
counting the reproduction as a third test would spend alpha on a result that
is not in question here.

READ THE FLOOR BEFORE THE p. A two-sided signed-rank test on n families
cannot return below ``2/2**n`` whatever the data do, so a unanimous result
lands exactly on that floor and no lower. At six families the floor is
0.03125, and Holm over two confirmatory contrasts doubles it past 0.05: a
unanimous six-family result therefore CANNOT be called significant after
adjustment, however large the effect. The macros below emit the floor and its
adjusted value so prose can state that rather than quote a p-value that looks
like evidence of a strength the design cannot deliver.

WHAT THIS FILE DOES NOT CLAIM. It measures one fitting budget: two coordinate
ascent starts, one pass, the grid in ``dense_block_campaign.SIGNED_RHO_GRID``,
four targets and the histories the driver sets. "Free covariance is worse" is
not a statement this design can support and the prose must not make it.
Whether the ascent ever selected a negative entry is a separate question that
the campaign artefacts cannot answer at all, because no fitted matrix reaches
them; ``scripts/covariance_sign_audit.py`` answers it by replay and its
summary is folded in here when it exists.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# The sibling generator owns the loader, the completeness rule and the
# summary statistic for this sweep. Importing them rather than restating them
# is deliberate: both files read the same artefacts, and a second copy of
# "which families are complete" would be a second answer to that question.
from generality_acquisition_table import (  # noqa: E402
    complete_families, expected_cells, fmt, fmt_ci, fmt_floor, fmt_p, load,
    protocol, rel, summarize, to_families)

# Row labels come from the house lookup, NOT from the sibling generator's
# wider one. The two differ on exactly one family and differ on purpose: the
# sibling's entry renders it lower case for use inside a sentence, and its own
# docstring asks any file that emits a family ROW to use the house spelling
# instead, so this table column-aligns with the family tables already in the
# supplement rather than introducing a second spelling of one row.
from family_inference_audit import family_label  # noqa: E402

RESULTS = ROOT / "results" / "generality"
OUT_TABLE = ROOT / "report" / "generated" / "table_covariance_structure.tex"
OUT_MACROS = ROOT / "report" / "generated" / "macros_covariance.tex"
OUT_JSON = ROOT / "results" / "covariance_structure.json"
SIGN_AUDIT = ROOT / "results" / "covariance_sign_audit.json"
"""Written by ``scripts/covariance_sign_audit.py``. Optional: without it the
table still renders and the sign macros are simply absent, which is the right
failure for a file produced by a separate, slower step."""

ACQUISITION = "ei"
"""The rule this sweep's covariance stage runs under.

The acquisition stage of the same driver runs two further rules, but only
against the shared-covariance arm. Pooling a flexible-covariance cell with an
alternative-rule cell would vary two things at once, so this file reads one
rule and says which.
"""

BASELINE = "stl"
RESTRICTED = "mt"
FLEXIBLE = "mt_free"

CONTRASTS = (
    {"key": "sharedMinusStl", "a": RESTRICTED, "b": BASELINE,
     "label": "mt $-$ stl", "confirmatory": False,
     "note": "published gain, reproduced inside this sweep"},
    {"key": "freeMinusStl", "a": FLEXIBLE, "b": BASELINE,
     "label": "mt\\_free $-$ stl", "confirmatory": True,
     "note": "does the gain survive the relaxation"},
    {"key": "freeMinusMt", "a": FLEXIBLE, "b": RESTRICTED,
     "label": "mt\\_free $-$ mt", "confirmatory": True,
     "note": "what the relaxation costs"},
)

CONFIRMATORY = tuple(c["key"] for c in CONTRASTS if c["confirmatory"])


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm adjusted p values, preserving labels and monotonicity.

    Restated here rather than imported, matching the house pattern: the same
    six lines already sit in ``family_inference_audit``, ``revision_stats``
    and ``summarize_crossed_auxiliary``, each beside the numbers it adjusts.
    ``tests/test_covariance_structure_table.py`` checks this copy against the
    house one so the duplication cannot drift into a disagreement.
    """
    ordered = sorted(pvalues, key=pvalues.get)
    result, running = {}, 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * pvalues[key]))
        result[key] = running
    return result


def recall_points(art: dict, a: str, b: str) -> np.ndarray:
    """Per-campaign top-k recall difference, arm ``a`` minus arm ``b``, points.

    Paired within a campaign. Every arm in a cell starts from the same initial
    design and sees the same history by construction, so the difference is
    between surrogates and not between draws.

    Computed in units of ``1/k`` rather than on the stored floats. Recall is a
    count of the true top-k, so every value sits exactly on that grid, but
    one tenth has no exact binary form and summing a hundred-odd of them
    leaves a residue near 1e-16. Where two arms genuinely tie, that residue
    carries a sign. One cell in this sweep does tie exactly, and read as
    floats its mean difference is -2.2e-16, which counts as a win for one arm
    and hides a zero from the signed-rank test that should have barred the
    exact form. In integer units a tie sums to exactly zero and stays zero
    through the mean, whatever the campaign count.
    """
    x = np.asarray(art["arms"][a]["recall"], dtype=float)
    y = np.asarray(art["arms"][b]["recall"], dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"{art.get('_path')}: {a} has {x.shape} campaigns "
                         f"and {b} has {y.shape}; they are not paired")
    if "k" not in art:
        raise ValueError(f"{art.get('_path')}: no k recorded, so the recall "
                         "grid is unknown and a tie cannot be told from a "
                         "rounding residue")
    k = int(art["k"])
    xi, yi = np.rint(x * k), np.rint(y * k)
    off = max(float(np.abs(x * k - xi).max(initial=0.0)),
              float(np.abs(y * k - yi).max(initial=0.0)))
    if off > 1e-6:
        raise ValueError(
            f"{art.get('_path')}: recall sits {off:.3g} off the 1/{k} grid, "
            "so snapping to it would invent a value rather than recover one")
    return (xi - yi) * (100.0 / k)


def covariance_cells(cells: dict) -> dict:
    """Cells holding every arm this file compares.

    A cell from the driver's acquisition stage carries only the baseline and
    the restricted arm. Those are real cells and they are not incomplete
    runs, so this selects rather than complains.
    """
    needed = {BASELINE, RESTRICTED, FLEXIBLE}
    return {k: art for k, art in cells.items()
            if needed <= set(art.get("arms", {}))}


def check_protocol(cells: dict) -> list[str]:
    """Settings that must agree before cells of one family are averaged.

    History is per family in this sweep, so the comparison is within family
    and the protocol is checked within family too.
    """
    by_family = defaultdict(dict)
    for (family, budget), art in cells.items():
        by_family[family][budget] = art
    complaints = []
    for family, budgets in sorted(by_family.items()):
        seen = {}
        for budget, art in sorted(budgets.items()):
            seen[budget] = protocol(art)
        distinct = set(seen.values())
        if len(distinct) > 1:
            complaints.append(
                f"{family}: cells disagree on protocol {sorted(seen)}")
    return complaints


def analyse(cells: dict, plan: dict) -> dict:
    """Family-level paired contrasts, with the floor beside every p."""
    families = complete_families(cells, plan)
    out = {"families": families, "n_families": len(families), "contrasts": {}}
    for spec in CONTRASTS:
        # Restricted to the families the statistics are formed over, so the
        # cell counts and the family test describe the same runs. A family
        # holding only one of its two budgets contributes neither, because a
        # half-family would shift its own mean and counting its cells here
        # would let prose quote a cell total the test never saw.
        per_cell = {k: float(recall_points(art, spec["a"], spec["b"]).mean())
                    for k, art in cells.items() if k[0] in set(families)}
        per_family = to_families(per_cell, families)
        stats = summarize(per_family.values())
        # Counted, never inferred. `summarize` returns how many values are
        # positive, and reading "none positive" as "all negative" is wrong
        # the moment one is an exact tie, which one cell in this sweep is.
        # Both levels are counted because the table reports families and the
        # prose reports cells.
        fam = list(per_family.values())
        cell = list(per_cell.values())
        out["contrasts"][spec["key"]] = {
            **{k: spec[k] for k in ("key", "a", "b", "label", "confirmatory",
                                    "note")},
            "per_cell": {f"{f}_b{b}": v for (f, b), v in sorted(per_cell.items())},
            "per_family": per_family,
            **stats,
            "negative": sum(1 for v in fam if v < 0),
            "zero": sum(1 for v in fam if v == 0),
            "n_cells": len(cell),
            "cells_positive": sum(1 for v in cell if v > 0),
            "cells_negative": sum(1 for v in cell if v < 0),
            "cells_zero": sum(1 for v in cell if v == 0),
        }
    raw = {k: out["contrasts"][k]["p"] for k in CONFIRMATORY
           if out["contrasts"][k].get("p") is not None}
    adjusted = holm(raw) if len(raw) == len(CONFIRMATORY) else {}
    for key, value in adjusted.items():
        out["contrasts"][key]["p_holm"] = value
    out["holm_over"] = len(CONFIRMATORY)
    return out


def build_rows(analysis: dict, n_expected: int, n_cells: int,
               complete: bool = True) -> list[str]:
    """The table body. One row per family, one column per contrast.

    A partial sweep still renders its rows, because a human reading the file
    wants to see what has landed. It is preceded by an undefined control
    sequence so that a document which \\input{}s it stops with a name that
    says why, rather than typesetting a table of however many families
    happen to exist. The rows below it are then never reached by LaTeX, and
    are there for the reader of the file rather than for the document.
    """
    rows = ["% Generated by scripts/covariance_structure_table.py; do not edit."]
    if not complete:
        rows.append(f"% PARTIAL: {n_cells} of {n_expected} planned cells.")
        rows.append("\\covSweepIncompleteRefusingToRender")
    rows += ["\\begin{tabular}{lrrr}", "\\toprule",
            "Family & " + " & ".join(c["label"] for c in CONTRASTS) + " \\\\",
            "\\midrule"]
    contrasts = [analysis["contrasts"][c["key"]] for c in CONTRASTS]
    for family in analysis["families"]:
        cells = " & ".join(
            fmt(c["per_family"][family]) if family in c["per_family"] else "---"
            for c in contrasts)
        rows.append(f"{family_label(family)} & {cells} \\\\")
    rows.append("\\midrule")
    rows.append("Mean & " + " & ".join(
        fmt(c["mean"]) if c.get("n") else "---" for c in contrasts) + " \\\\")
    rows.append("95\\% CI & " + " & ".join(
        fmt_ci(c["ci95"]) if c.get("n") else "---" for c in contrasts) + " \\\\")
    rows.append("Positive & " + " & ".join(
        f"{c['positive']}/{c['n']}" if c.get("n") else "---"
        for c in contrasts) + " \\\\")
    rows.append("$p$ & " + " & ".join(
        fmt_p(c.get("p")) for c in contrasts) + " \\\\")
    rows.append("\\bottomrule")
    rows.append("\\end{tabular}")
    rows.append(f"% {n_cells} of {n_expected} planned cells")
    return rows


def load_sign_audit(path: Path = None) -> dict | None:
    """The replay that recovers what the fits actually selected, if produced."""
    path = SIGN_AUDIT if path is None else path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# Reported in this order, and both of them always. The first is much the
# stronger; quoting it alone would be choosing the better of two correlations
# after seeing both, which is the behaviour this paper exists to criticise.
ASSOCIATION_CONTRASTS = ("freeMinusStl", "freeMinusMt")


def association(analysis: dict, sign: dict | None) -> dict | None:
    """How often a family's fits took a negative entry, against what the
    relaxation did in that family.

    The reading this supports is that the gap is variance rather than bias:
    the ascent reaches for negative couplings where the targets inform each
    other least, and that is where it has least to gain. The rate comes from
    the replay and the contrasts from the campaign, so the association is
    between two quantities neither of which was fitted to the reading.

    ``None`` unless the replay covers EXACTLY the families the campaign
    analysis does. A correlation computed over a subset would be quoted in a
    sentence whose family count came from somewhere else, which is the same
    defect as a partial sweep reaching prose, one level down.
    """
    if not sign or not sign.get("per_family"):
        return None
    rates = {f["family"]: 100.0 * f["fraction_fits_with_negative_entry"]
             for f in sign["per_family"]}
    families = analysis["families"]
    if set(rates) != set(families) or len(families) < 3:
        return None
    x = [rates[f] for f in families]
    out = {"n": len(families), "rates": rates, "contrasts": {}}
    for key in ASSOCIATION_CONTRASTS:
        per_family = analysis["contrasts"][key]["per_family"]
        r = spearmanr(x, [per_family[f] for f in families])
        out["contrasts"][key] = {"rho": float(r.statistic),
                                 "p": float(r.pvalue)}
    return out


def sweep_is_complete(analysis: dict, plan: dict, n_cells: int,
                      n_expected: int) -> bool:
    """Has every planned family landed, at every budget planned for it?

    Completeness is read against the driver's own cell list, never against a
    count typed here, so a family or a budget added to the sweep makes this
    false until the new cells exist.

    No driver to read means completeness cannot be established, which counts
    as incomplete. That is the safe direction: the failure of an absent
    driver is then a block that will not build, not a block that quietly
    reports however many families happen to be on disk.
    """
    return (bool(plan)
            and set(analysis["families"]) == set(plan)
            and n_cells == n_expected)


INCOMPLETE_NOTE = (
    "% The sweep is INCOMPLETE, so no result macro is emitted and any block\n"
    "% quoting one fails to build with an undefined control sequence.\n"
    "%\n"
    "% This is deliberate. The family count is a number the prose puts in a\n"
    "% sentence, and a partial sweep has a true count that is smaller than\n"
    "% the study's. Emitting it would let a block render a sentence that is\n"
    "% internally consistent, locally accurate and wrong about the paper,\n"
    "% which no build step and no reader can catch. A missing macro is the\n"
    "% same error made loud: LaTeX stops and names it.\n"
    "%\n"
    "% Rerun scripts/covariance_structure_table.py once the remaining cells\n"
    "% land and the macros appear with no further change.")


_COUNT_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven",
                "eight", "nine", "ten", "eleven", "twelve", "thirteen",
                "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
                "nineteen", "twenty")
"""Far enough to spell every count this sweep can reach. The cell total is the
binding one: a sweep of seven families at two budgets reaches fourteen, and a
number falling back to digits mid-sentence would read as a measurement."""


def count_word(n: int) -> str:
    """A small count as a word, for a macro whose body lands mid-sentence."""
    return _COUNT_WORDS[n] if 0 <= n < len(_COUNT_WORDS) else str(n)


def sign_split(positive: int, negative: int, zero: int, total: int) -> str:
    """How a set of paired differences splits, with ties named.

    An exact tie is neither a win nor a loss, and the usual shorthand of
    reporting only how many were positive invites the reader to subtract and
    call the remainder negative. That subtraction is wrong wherever a tie
    exists, so every branch here states the ties or states that there are
    none by exhausting the total without them.
    """
    ties = ("" if not zero else
            f", and {count_word(zero)} "
            f"{'is an exact tie' if zero == 1 else 'are exact ties'}")
    if positive == 0 and zero == 0:
        return f"all {count_word(total)} are negative"
    if negative == 0 and zero == 0:
        return f"all {count_word(total)} are positive"
    if positive == 0:
        return (f"none is positive, {count_word(negative)} of "
                f"{count_word(total)} are negative{ties}")
    if negative == 0:
        return (f"none is negative, {count_word(positive)} of "
                f"{count_word(total)} are positive{ties}")
    return (f"{count_word(positive)} of {count_word(total)} are positive and "
            f"{count_word(negative)} negative{ties}")


def holm_floor_statement(n: int, holm_over: int, floor: float) -> str:
    """What the adjusted floor permits, with the price of it stated inline.

    A bare yes-or-no verdict on whether Holm can clear 0.05 is computed from
    the family count alone. It would therefore flip on the day a family lands,
    with no new observation behind it, and every sentence resting on the bare
    word would quietly reverse. Carrying the count and the floor inside the
    statement means prose cannot assert the conclusion without saying what
    bought it, and a reader can check the arithmetic from the sentence.
    """
    adjusted = min(1.0, holm_over * floor)
    opening = (f"at {count_word(n)} families the smallest adjusted $p$ "
               f"available to {count_word(holm_over)} contrasts is "
               f"{fmt_floor(adjusted)}")
    if adjusted < 0.05:
        return f"{opening}, so a contrast can fall below 0.05"
    return f"{opening}, so no contrast reaches 0.05 whatever the effect"


def build_macros(analysis: dict, plan: dict, plan_source: str, n_cells: int,
                 n_expected: int, sign: dict | None,
                 assoc: dict | None = None) -> list[str]:
    lines = ["% Generated by scripts/covariance_structure_table.py; "
             "do not edit."]

    n = analysis["n_families"]
    if not sweep_is_complete(analysis, plan, n_cells, n_expected):
        lines.append(f"% {n_cells} of {n_expected} planned cells, "
                     f"{n} of {len(plan) if plan else '?'} families, "
                     f"plan from {plan_source}.")
        lines.append(INCOMPLETE_NOTE)
        return lines

    def add(name: str, body: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")

    add("covFamilies", str(n))
    add("covPlannedFamilies", str(len(plan)))
    add("covCells", str(n_cells))
    add("covPlannedCells", str(n_expected))
    add("covPlanSource", plan_source)
    add("covAcquisition", ACQUISITION)

    # The floor is a property of n, not of the data, and the prose has to be
    # able to say so before it quotes any p.
    floor = min(1.0, 2.0 ** (1 - n)) if n else 1.0
    add("covFloor", fmt_floor(floor))
    add("covHolmFloor", fmt_floor(min(1.0, analysis["holm_over"] * floor)))
    add("covHolmFloorStatement",
        holm_floor_statement(n, analysis["holm_over"], floor))
    add("covHolmOver", str(analysis["holm_over"]))
    add("covHolmOverWord", count_word(analysis["holm_over"]))
    add("covFamiliesWord", count_word(n))

    for spec in CONTRASTS:
        c = analysis["contrasts"][spec["key"]]
        stem = "cov" + spec["key"][0].upper() + spec["key"][1:]
        if not c.get("n"):
            continue
        add(stem, fmt(c["mean"]))
        add(stem + "Ci", fmt_ci(c["ci95"]))
        add(stem + "P", fmt_p(c["p"]))
        add(stem + "Positive", str(c["positive"]))
        add(stem + "Negative", str(c["negative"]))
        add(stem + "Zero", str(c["zero"]))
        add(stem + "N", str(c["n"]))
        add(stem + "Split", sign_split(c["positive"], c["negative"],
                                       c["zero"], c["n"]))
        add(stem + "Cells", str(c["n_cells"]))
        add(stem + "CellsPositive", str(c["cells_positive"]))
        add(stem + "CellsNegative", str(c["cells_negative"]))
        add(stem + "CellsZero", str(c["cells_zero"]))
        add(stem + "CellSplit", sign_split(
            c["cells_positive"], c["cells_negative"], c["cells_zero"],
            c["n_cells"]))
        # Which test actually ran. A zero or a tie sends `summarize` to the
        # normal approximation, and a p from that is not bounded by the exact
        # floor quoted beside it.
        add(stem + "PMethod", c["p_method"])
        values = list(c["per_cell"].values())
        add(stem + "CellMin", fmt(min(values)))
        add(stem + "CellMax", fmt(max(values)))
        if "p_holm" in c:
            add(stem + "PHolm", fmt_p(c["p_holm"]))

    # How many families kept the gain under the relaxation, which is the
    # reading the block has to protect against being inverted.
    free_stl = analysis["contrasts"]["freeMinusStl"]
    if free_stl.get("n"):
        add("covFreeKeepsGain", str(free_stl["positive"]))
        add("covFreeLosesGain", str(free_stl["n"] - free_stl["positive"]))

    if sign:
        add("covSignFits", str(sign["n_fits"]))
        add("covSignNegativeFits", str(sign["fits_with_negative_entry"]))
        add("covSignNegativePct",
            f"{100 * sign['fraction_fits_with_negative_entry']:.1f}")
        add("covSignNegativeEntries", str(sign["negative_pair_entries"]))
        add("covSignTotalEntries", str(sign["total_pair_entries"]))
        add("covSignEntryPct",
            f"{100 * sign['fraction_pair_entries_negative']:.1f}")
        add("covSignMostNegative", fmt(sign["min_off_diagonal"]))
        add("covSignRepeats", str(sign["repeats_per_family"]))
        add("covSignFamilies", str(sign["n_families"]))
        add("covSignAnyNegative",
            "yes" if sign["fits_with_negative_entry"] else "no")
        # How unevenly the freedom was used. One pooled percentage hides a
        # spread wide enough to change the reading: a family that almost never
        # takes a negative is not evidence about what negatives do.
        rates = sorted(100 * f["fraction_fits_with_negative_entry"]
                       for f in sign["per_family"])
        add("covSignFamilyMinPct", f"{rates[0]:.1f}")
        add("covSignFamilyMaxPct", f"{rates[-1]:.1f}")
        # Whether the most negative selection sits at the edge of the grid it
        # was chosen from. This file's own surrogate documents why that
        # matters: a value at the edge of its grid is a wall, not an estimate,
        # so the EXTENT of the negative coupling is not identified even when
        # its existence is.
        offered = [v for v in sign["negative_candidates_offered"]]
        at_edge = bool(offered) and sign["min_off_diagonal"] <= min(offered)
        add("covSignAtGridEdge", "yes" if at_edge else "no")

    if assoc:
        # Both correlations, the stronger first, and the n beside them. The
        # weaker one is emitted precisely because it is weaker: a reader who
        # sees only the strong one cannot tell whether a second was computed.
        add("covAssocN", str(assoc["n"]))
        for key, stem in zip(ASSOCIATION_CONTRASTS,
                             ("covAssocGain", "covAssocCost")):
            add(stem + "Rho", fmt(assoc["contrasts"][key]["rho"]))
            add(stem + "P", fmt_p(assoc["contrasts"][key]["p"]))
    return lines


def main() -> int:
    by_rule = load(RESULTS)
    cells = covariance_cells(by_rule.get(ACQUISITION, {}))
    if not cells:
        raise SystemExit(
            f"no cells under {rel(RESULTS)} carry all of "
            f"{BASELINE}, {RESTRICTED}, {FLEXIBLE} under {ACQUISITION}")

    complaints = check_protocol(cells)
    if complaints:
        raise SystemExit("protocol mismatch:\n  " + "\n  ".join(complaints))

    plan, plan_source = expected_cells()
    n_expected = sum(len(b) for b in plan.values()) if plan else len(cells)
    analysis = analyse(cells, plan)

    sign = load_sign_audit()
    assoc = association(analysis, sign)
    complete = sweep_is_complete(analysis, plan, len(cells), n_expected)
    rows = build_rows(analysis, n_expected, len(cells), complete)
    macros = build_macros(analysis, plan, plan_source, len(cells), n_expected,
                          sign, assoc)

    for path in (OUT_TABLE, OUT_MACROS, OUT_JSON):
        path.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.write_text("\n".join(rows) + "\n", encoding="utf-8")
    OUT_MACROS.write_text("\n".join(macros) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps(
        {"acquisition": ACQUISITION, "n_cells": len(cells),
         "n_expected": n_expected, "plan_source": plan_source,
         "sign_audit": sign, "association": assoc, **analysis},
        indent=2, allow_nan=False),
        encoding="utf-8")

    print(f"{len(cells)} of {n_expected} planned cells, "
          f"{analysis['n_families']} complete families"
          + ("" if complete else "  -- SWEEP INCOMPLETE, no result macros"))
    for spec in CONTRASTS:
        c = analysis["contrasts"][spec["key"]]
        if not c.get("n"):
            continue
        tag = "confirmatory" if spec["confirmatory"] else "reference"
        holm_s = (f" Holm={c['p_holm']:.5f}" if "p_holm" in c else "")
        ties = (f" [{c['zero']} family tie]" if c["zero"] else "")
        cell_ties = (f", {c['cells_zero']} tied" if c["cells_zero"] else "")
        print(f"  {spec['label']:<18s} {c['mean']:+6.2f} pts  "
              f"positive {c['positive']}/{c['n']}{ties}  "
              f"p={c['p']:.5f}{holm_s}  ({tag})")
        print(f"    cells {c['cells_positive']}+ {c['cells_negative']}- "
              f"of {c['n_cells']}{cell_ties}")
    floor = min(1.0, 2.0 ** (1 - analysis["n_families"]))
    print(f"  signed-rank floor {fmt_floor(floor)}, "
          f"Holm over {analysis['holm_over']} "
          f"{fmt_floor(min(1.0, analysis['holm_over'] * floor))}")
    if assoc is None:
        print("  association withheld: replay does not cover these families")
    else:
        for key, name in zip(ASSOCIATION_CONTRASTS, ("gain", "cost")):
            c = assoc["contrasts"][key]
            print(f"  negatives vs {name:<5s} rho={c['rho']:+.3f} "
                  f"p={c['p']:.3f} n={assoc['n']}")
    if sign is None:
        print("  sign audit absent; sign macros not emitted")
    else:
        print(f"  sign audit: {sign['fits_with_negative_entry']}/"
              f"{sign['n_fits']} fits selected a negative entry, "
              f"most negative {sign['min_off_diagonal']:+.3f}")
    for path in (OUT_TABLE, OUT_MACROS, OUT_JSON):
        print(f"  wrote {rel(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
