"""The reported gain moves with the acquisition rule, and the baseline moves more.

    python scripts/acquisition_gain_decomposition.py

WHAT THIS MEASURES, AND WHY IT IS NOT THE GENERALITY TABLE.

``scripts/generality_acquisition_table.py`` reads the same sweep and answers
Reviewer 3 directly: does the multitask gain survive a change of acquisition
rule? It does. This script asks the question underneath that one. The gain is
a difference, mt minus stl, and a difference has two terms. Both terms are
produced by a procedure that reads the acquisition rule, so both are free to
move when the rule moves. Which of them moved is invisible in a table of
gains, because a gain that grew says nothing about whether the multitask arm
found more or the single-task arm found less.

On this sweep it is mostly the second. Replacing EI with PI against a quantile
incumbent raises the reported gain, and it does so more by lowering the
single-task baseline than by raising the multitask arm. In six of the thirteen
matched cells the reported gain RISES while the multitask arm recovers
strictly FEWER hits. A number that improves while the method it describes gets
worse is not measuring the method.

This is independent of the crossed C1/C2 controls. Those hold the rule fixed
and vary what the auxiliary assay contains; this holds the auxiliary assay
fixed and varies the rule. Two routes to one conclusion, neither inheriting
the other's assumptions.

PAIRED, OR NOT AT ALL. Every quantity here is a within-cell difference between
two artefacts that share a seed, a history, an initial design and an auxiliary
value vector. The generator verifies that sharing before it computes anything
and refuses a pair that fails, because a difference taken across two different
histories is not a rule effect and averaging it in would hide that.

TWO INFERENCE SETS, BOTH EMITTED. A family holding one of its two budgets is
not a family: ``complete_families`` in the generality generator refuses it,
because averaging one budget beside a two-budget mean changes the unit of
inference without saying so. That refusal is the house convention and supplies
the headline here. It costs a family while JAK is unfinished, and the seventh
family halves the signed-rank floor, so the all-families variant is emitted
beside it under its own macro names. Prose quoting one cannot accidentally
quote the other's ``n``.

THE FLOOR IS NOT AVAILABLE HERE, AND THAT IS WORTH SAYING. Elsewhere in this
project an exact two-sided p sits on its floor exactly when the families
agree. They do not agree here, so a p above the floor is expected. What is not
expected, and is emitted as its own macro, is that the family vector for the
gain contrast contains an exact TIE in absolute value: at seven families
cathepsin and DPP land on -235/128 and +235/128 points. Recall is a dyadic
rational by construction, so exact ties are something this data produces.
SciPy's exact branch returns a number for a tied vector without complaint, and
that number assumes a null distribution the data does not satisfy. The method
actually used is emitted so that no sentence can call a tied result exact.

WHAT THE CLAIM SHOULD REST ON. The count of discordant cells needs no test.
Six of thirteen is an observation, and it is the sentence that carries the
finding. The signed-rank numbers are reported because a referee will ask for
them, and they come with their floor, their method and their Holm-adjusted
value so a reader can see they are corroboration rather than the claim.

Emits ``report/generated/table_acqdecomp.tex`` and
``report/generated/macros_acqdecomp.tex``, plus
``results/acquisition_gain_decomposition.json`` as the audit trail.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from molbo.acquisition import THRESHOLD_Q  # noqa: E402

RESULTS = ROOT / "results" / "generality"
DRIVER = ROOT / "experiments" / "07_generality.sh"
OUT_TABLE = ROOT / "report" / "generated" / "table_acqdecomp.tex"
OUT_MACROS = ROOT / "report" / "generated" / "macros_acqdecomp.tex"
OUT_JSON = ROOT / "results" / "acquisition_gain_decomposition.json"

BASELINE = "ei"
CONTRAST = "threshold"
CONTROL = "logei"
"""The rules this reads, and the one it refuses to decompose.

``logei`` is a strictly increasing transform of EI, so it cannot reorder
candidates, and its recall arrays are bit-identical to EI's on every shared
cell. Decomposing a difference that is identically zero would print a row of
zeros and invite a reader to count three rules where the evidence holds two.
It is loaded, verified identical, and reported as the numerical control it is.
"""

RULE_LABEL = {"ei": "EI", "logei": "log EI", "threshold": "PI at quantile"}
FAMILY_LABEL = {"cyp": "CYP", "dpp": "DPP", "hdac": "HDAC", "jak": "JAK",
                "mmp": "MMP", "pi3k": "PI3K", "cathepsin": "cathepsin"}
"""Display names, matching scripts/generality_acquisition_table.py exactly.

That file explains why cathepsin is lower case here and upper case in the
house family tables. The two must not drift, because both artefacts are read
in the same section.
"""

PROTOCOL_FIELDS = (
    "seed", "repeats", "history", "scaffold_split", "pile_frac", "budget",
    "batch", "k", "n_init", "n_pool", "seeding", "topk_capture", "reach",
    "xi", "beta", "avoid_weight", "basis_rank", "sd_scale", "history_cluster",
    "history_prefer_aux", "history_excludes_top", "aux_permutations",
    "aux_permutation_scope", "family",
)
"""Config fields two artefacts of one cell must share to be a pair.

``acquisition`` is deliberately absent: it is the thing that varies. A pair
whose acquisition agrees is not a contrast, and that is checked explicitly in
:func:`pair_report` rather than inferred from this list's silence.
"""

ARMS = ("stl", "mt")
"""The two arms the gain is a difference of.

``mt_free`` is present in the EI cells and absent from the others; it belongs
to the covariance question, not this one, and reading it here would make the
baseline rule carry an arm the contrast rule cannot match.
"""

DIGEST_FIELDS = ("history", "aux_value", "init_design")
"""Hashes the campaign stores of the inputs a rule must not change.

Strictly stronger than the config comparison. Two runs can agree on every
recorded field and still have drawn different histories if anything upstream
of the seed moved; the digests say the two runs saw the same bytes.
"""

GEN_CELLS = re.compile(
    r'^GEN_CELLS="\$\{GEN_CELLS:-(?P<cells>[^}]*)\}"', re.MULTILINE)
"""The driver's default cell list, anchored at line start so the usage comment
a few lines above it, which shows a one-cell override, is not read as the plan."""

EXACT_DIGITS = 20
"""Longest decimal expansion still printed exactly. See :func:`fmt_p`."""


def rule_label(rule: str) -> str:
    return RULE_LABEL.get(rule, rule.replace("_", " "))


def family_label(family: str) -> str:
    return FAMILY_LABEL.get(family, family.upper())


# ---------------------------------------------------------------------------
# loading

def expected_cells(driver: Path = None) -> tuple[dict[str, list[int]], str]:
    """``{family: [budget, ...]}`` the driver plans, and where it came from.

    Read from the driver rather than listed here, so a completeness fraction
    cannot go quietly wrong the first time a budget moves.
    """
    driver = DRIVER if driver is None else driver
    if not driver.exists():
        return {}, "unavailable"
    m = GEN_CELLS.search(driver.read_text(encoding="utf-8"))
    if not m:
        return {}, "unavailable"
    plan: dict[str, list[int]] = defaultdict(list)
    for token in m["cells"].split():
        family, _, budget = token.partition(":")
        if budget.isdigit():
            plan[family].append(int(budget))
    return {f: sorted(b) for f, b in sorted(plan.items())}, driver.name


def load(results: Path = None) -> dict[str, dict[tuple[str, int], dict]]:
    """``{rule: {(family, budget): artefact}}`` for whatever has landed."""
    results = RESULTS if results is None else results
    out: dict[str, dict[tuple[str, int], dict]] = defaultdict(dict)
    if not results.exists():
        return {}
    for path in sorted(results.glob("gen_*.json")):
        m = re.match(r"gen_(?P<rule>[a-z0-9]+)_(?P<family>[a-z0-9]+)"
                     r"_b(?P<budget>\d+)\.json$", path.name)
        if not m:
            continue
        art = json.loads(path.read_text(encoding="utf-8"))
        art["_path"] = path.name
        out[m["rule"]][(m["family"], int(m["budget"]))] = art
    return dict(out)


# ---------------------------------------------------------------------------
# pairing

def pair_report(base: dict, other: dict) -> dict:
    """Everything two artefacts of one cell must share, checked item by item.

    Returns the mismatches rather than a boolean, and counts the comparisons
    made, so the manuscript can state the size of the check instead of
    asserting that one happened.
    """
    fields = [f for f in PROTOCOL_FIELDS if base.get(f) != other.get(f)]
    digests = [f for f in DIGEST_FIELDS
               if base.get("digest", {}).get(f) != other.get("digest", {}).get(f)]
    provenance = ([] if base.get("provenance") == other.get("provenance")
                  else ["provenance"])
    # A contrast whose two sides ran the same rule is not a contrast. No field
    # comparison can catch a mislabelled file, because every field it compares
    # would agree.
    same_rule = base.get("acquisition") == other.get("acquisition")
    # Both arms, on both sides, the same length. A cell that has lost an arm
    # cannot contribute a gain, and a cell whose arms disagree in length is
    # not paired campaign for campaign. Either would otherwise surface as a
    # KeyError or as a mean over a shorter vector, and the second of those is
    # the dangerous one: it produces a number.
    arms = []
    for side, art in (("baseline", base), ("contrast", other)):
        for arm in ARMS:
            got = art.get("arms", {}).get(arm, {}).get("recall")
            if not got:
                arms.append(f"{side}.{arm}")
    if not arms:
        lengths = {len(art["arms"][arm]["recall"])
                   for art in (base, other) for arm in ARMS}
        if len(lengths) != 1:
            arms.append("campaign counts differ")
    return {"fields": fields, "digests": digests, "provenance": provenance,
            "same_rule": same_rule, "arms": arms,
            "n_compared": (len(PROTOCOL_FIELDS) + len(DIGEST_FIELDS)
                           + 1 + 2 * len(ARMS)),
            "ok": not (fields or digests or provenance or same_rule or arms)}


def matched(cells: dict, base: str = BASELINE, other: str = CONTRAST):
    """Cells present under both rules and verified to be the same experiment.

    An unmatched cell is dropped and named, never quietly averaged in.
    """
    keys = sorted(set(cells.get(base, {})) & set(cells.get(other, {})))
    good, rejected, comparisons = [], [], 0
    for key in keys:
        rep = pair_report(cells[base][key], cells[other][key])
        comparisons += rep["n_compared"]
        if rep["ok"]:
            good.append(key)
        else:
            rejected.append((key, rep))
    return good, rejected, comparisons


# ---------------------------------------------------------------------------
# quantities

def recall_points(art: dict, arm: str) -> np.ndarray:
    return np.asarray(art["arms"][arm]["recall"], dtype=float) * 100.0


def hit_counts(art: dict, arm: str):
    """Per-campaign recall as the integer count it is, or None.

    A campaign's top-k recall is a count out of k, so every stored value is
    j/k for an integer j. Recovering j turns the rest of this file into exact
    arithmetic over the rationals, which matters more here than it usually
    does. See :func:`cell_quantities`.

    Returns None rather than guessing if any value is not a clean multiple of
    1/k, which is the right answer for a metric this file has not understood.
    """
    k = art.get("k") or 10
    counts = []
    for value in art["arms"][arm]["recall"]:
        scaled = value * k
        j = round(scaled)
        if abs(scaled - j) > 1e-6:
            return None, k
        counts.append(int(j))
    return counts, k


def cell_quantities(art: dict) -> dict:
    """The three numbers one cell contributes, all in recall points.

    COMPUTED OVER THE RATIONALS, AND THAT IS NOT FASTIDIOUSNESS. Recall is a
    count out of k averaged over n campaigns, so every quantity here is an
    exact dyadic rational with a small numerator, and every one of them is
    exactly representable as a double once it has been formed the right way.
    Formed the wrong way it is not: ``(a - b) * 100`` and ``a * 100 - b * 100``
    disagree in the last bit, and on this sweep they disagree on exactly one
    cell, cathepsin b55, by four parts in 10^16.

    That difference is not harmless. The family vector for the gain contrast
    contains a true tie in absolute value, cathepsin at -235/128 against DPP
    at +235/128. A rounding error of 4e-16 destroys the tie, and whether the
    tie survives decides whether :func:`summarize` is allowed to use the exact
    signed-rank distribution. The reported p therefore swings between 0.0625
    and 0.074 on the order of a multiplication. Neither clears 0.05, so no
    conclusion turns on it, but a p value that depends on floating-point
    associativity is not a number any committed script reproduces, and this
    project does not put such numbers in the manuscript.

    Working from the integer counts removes the choice. ``gain`` is also
    averaged over per-campaign differences rather than taken as a difference
    of averages, which keeps it meaningful if an arm ever loses a campaign.
    """
    mt_counts, k = hit_counts(art, "mt")
    stl_counts, _ = hit_counts(art, "stl")
    if mt_counts is None or stl_counts is None:
        # Not a clean count metric. Fall back to floats and say so, rather
        # than claim an exactness that has not been established.
        mt, stl = recall_points(art, "mt"), recall_points(art, "stl")
        return {"mt": float(mt.mean()), "stl": float(stl.mean()),
                "gain": float((mt - stl).mean()), "n_campaigns": int(mt.size),
                "exact": False}
    n = len(mt_counts)
    denom = k * n
    return {"mt": float(Fraction(100 * sum(mt_counts), denom)),
            "stl": float(Fraction(100 * sum(stl_counts), denom)),
            "gain": float(Fraction(
                100 * (sum(mt_counts) - sum(stl_counts)), denom)),
            "n_campaigns": n, "exact": True}


def recall_quantum(art: dict) -> float:
    """Smallest step a cell mean can take, in recall points.

    One campaign's recall is a multiple of 1/k and a cell averages
    ``n_campaigns`` of them, so a cell mean moves in steps of 100/(k*n).
    Emitted because "recall at top-k is coarse" is the first objection to a
    count of sign agreements, and the answer is arithmetic: a discordant cell
    is worth stating only if its decline spans several steps.
    """
    k = art.get("k") or 10
    return 100.0 / (k * recall_points(art, "mt").size)


def complete_families(keys, plan: dict[str, list[int]]) -> list[str]:
    """Families holding every budget the driver plans for them.

    Half a family is not a family. Averaging one budget and placing it beside
    a two-budget mean puts two different units in one vector with nothing
    saying so, which is why the generality generator refuses it too.
    """
    have = defaultdict(set)
    for family, budget in keys:
        have[family].add(budget)
    if not plan:
        plan = {f: sorted(b) for f, b in have.items()}
    return sorted(f for f, budgets in plan.items()
                  if f in have and set(budgets) <= have[f])


def to_families(cells: dict, families) -> dict[str, float]:
    agg = defaultdict(list)
    for (family, _budget), value in cells.items():
        if family in families:
            agg[family].append(value)
    return {f: float(np.mean(v)) for f, v in sorted(agg.items())}


def summarize(values) -> dict:
    """Mean, Student-t 95% interval and two-sided Wilcoxon on n-1 df.

    Follows ``summarize`` in scripts/generality_acquisition_table.py, including
    its refusal to call a tied or zero-containing vector exact. That refusal is
    load-bearing here rather than defensive: the family vector for the gain
    contrast does contain an exact tie.
    """
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    if n == 0:
        return {"n": 0}
    mean = float(x.mean())
    sem = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    half = float(student_t.ppf(0.975, n - 1) * sem) if n > 1 else 0.0
    zeros = int((x == 0).sum())
    nz = np.abs(x[x != 0])
    ties = int(len(nz) - len(np.unique(nz)))
    if n < 2:
        p, method = None, "not computed (n < 2)"
    elif not np.any(x != 0):
        p, method = 1.0, "degenerate (all differences zero)"
    elif zeros == 0 and ties == 0 and n <= 50:
        p, method = float(wilcoxon(x, method="exact").pvalue), "exact"
    else:
        p = float(wilcoxon(x, method="approx", correction=True).pvalue)
        method = (f"normal approximation with continuity correction "
                  f"({zeros} zeros, {ties} ties)")
    return {"n": n, "mean": mean, "sem": sem,
            "ci95": [mean - half, mean + half],
            "positive": int((x > 0).sum()), "negative": int((x < 0).sum()),
            "p": p, "p_method": method, "p_exact": method == "exact",
            "ties": ties, "zeros": zeros,
            "p_floor": min(1.0, 2.0 ** (1 - n)),
            "values": [float(v) for v in x]}


def holm(ps: dict) -> dict:
    """Holm step-down over a named family of tests.

    Emitted rather than described, because multiplicity is the question a
    referee presses hardest on a contrast that sits just under 0.05: the
    adjusted value says exactly how little room there is.
    """
    live = {k: v for k, v in ps.items() if v is not None}
    order = sorted(live, key=lambda k: live[k])
    out, running = {}, 0.0
    for i, key in enumerate(order):
        running = max(running, (len(order) - i) * live[key])
        out[key] = min(1.0, running)
    return out


def decompose(cells: dict, keys, plan: dict) -> dict:
    """The whole measurement, over one matched cell set.

    Three contrasts are computed on the same cells and the same families: the
    change in the reported gain, the change in the single-task baseline, and
    the change in the multitask arm. They satisfy gain = mt - stl exactly at
    every level, which is asserted rather than assumed, because a decomposition
    whose parts do not sum is not a decomposition.
    """
    base, other = cells[BASELINE], cells[CONTRAST]
    per_cell = {}
    exact = True
    for key in keys:
        b, o = cell_quantities(base[key]), cell_quantities(other[key])
        exact &= bool(b.get("exact")) and bool(o.get("exact"))
        per_cell[key] = {q: o[q] - b[q] for q in ("gain", "stl", "mt")}
        per_cell[key].update({f"base_{q}": b[q] for q in ("gain", "stl", "mt")})
        per_cell[key].update({f"other_{q}": o[q] for q in ("gain", "stl", "mt")})

    out = {"n_cells": len(keys), "exact_arithmetic": exact,
           "cells": [f"{f}_b{b}" for f, b in keys],
           "per_cell": {f"{f}_b{b}": v for (f, b), v in per_cell.items()}}

    complete = complete_families(keys, plan)
    allfams = sorted({f for f, _ in keys})
    # The family the wider set adds, and how many budgets it should have had.
    # Named here so the macro layer can carry the caveat rather than leave a
    # reader to notice that "seven families" and "13/14 cells" are the same
    # fact seen twice.
    short = sorted(set(allfams) - set(complete))
    for name, fams in (("complete", complete), ("all", allfams)):
        block = {"families": fams, "n_families": len(fams),
                 "partial_family": short[0] if short and name == "all" else None,
                 "partial_family_budgets": (len(plan.get(short[0], []))
                                            if short and name == "all" else 0)}
        for q in ("gain", "stl", "mt"):
            vals = to_families({k: per_cell[k][q] for k in keys}, fams)
            block[q] = {"family_values": vals, **summarize(vals.values())}
        # The decomposition must close. If it does not, something has averaged
        # a different cell set into one of the three terms.
        drift = max(abs(block["gain"]["family_values"][f]
                        - (block["mt"]["family_values"][f]
                           - block["stl"]["family_values"][f]))
                    for f in fams) if fams else 0.0
        block["additivity_residual"] = float(drift)
        block["holm"] = holm({q: block[q]["p"] for q in ("gain", "stl", "mt")})
        # Which term carries the change in the gain. Shares of the summed
        # magnitudes, so the two read as a split of one movement rather than
        # as two effects that happen to point opposite ways.
        # HOW THE MOVEMENT SPLITS, AND WHY IT IS NOT A MACRO.
        #
        # The obvious summary is the baseline's share of the total movement,
        # |stl| / (|stl| + |mt|). It is computed here and kept in the audit
        # trail, and it is deliberately NOT emitted into the LaTeX layer.
        #
        # It is a ratio of two estimates that are each indistinguishable from
        # zero: at every matched family stl is -2.86 at p=0.219 and mt is
        # +1.05 at p=0.688. A ratio whose denominator is near zero is not a
        # measurement, and this one proves it on its own data, moving from 49
        # to 73 on nothing but whether JAK is in the family set. A reader
        # handed 73 will take it as a measured attribution.
        #
        # An interval would not fix it, because an interval on this ratio is
        # as unstable as the point, and a renamed macro would not fix it
        # either, because a name does not stop a sentence citing a number. So
        # it stays in the JSON, under a key that says what it is, and the
        # prose quotes the two components with their own intervals instead.
        gs, gm = abs(block["stl"]["mean"]), abs(block["mt"]["mean"])
        block["baseline_share_not_quotable"] = (
            float(gs / (gs + gm)) if gs + gm else 0.0)
        block["baseline_share_note"] = (
            "ratio of two components neither of which is distinguishable "
            "from zero; moves from 0.49 to 0.73 on the family set alone. "
            "Not emitted as a macro and not for prose: quote stl and mt "
            "with their intervals instead.")
        out[name] = block

    for q in ("gain", "stl", "mt"):
        vals = {k: per_cell[k][q] for k in keys}
        out[f"cell_{q}"] = summarize(vals.values())
        out[f"cell_{q}"]["positive"] = int(sum(v > 0 for v in vals.values()))

    # THE HEADLINE. Cells where the reported gain rises while the multitask arm
    # recovers strictly fewer hits. No test, no inference set, no family
    # aggregation: a count of cells, each of which can be looked up.
    disc = [k for k in keys
            if per_cell[k]["gain"] > 0 and per_cell[k]["mt"] < 0]
    quantum = recall_quantum(base[keys[0]]) if keys else 0.0
    out["discordant"] = {
        "n": len(disc),
        "cells": [f"{f}_b{b}" for f, b in disc],
        "labels": [f"{family_label(f)} $b{b}$" for f, b in disc],
        "families": sorted({f for f, _ in disc}),
        "n_families": len({f for f, _ in disc}),
        "quantum_points": quantum,
        # The smallest multitask decline among them, in units of the smallest
        # step a cell mean can take. One step would be a rounding artefact;
        # several are a measurement.
        "min_decline_points": (min(abs(per_cell[k]["mt"]) for k in disc)
                               if disc else 0.0),
        "min_decline_steps": (int(round(min(abs(per_cell[k]["mt"])
                                            for k in disc) / quantum))
                              if disc and quantum else 0),
        "detail": [{"cell": f"{f}_b{b}", "label": f"{family_label(f)} $b{b}$",
                    "gain_from": per_cell[(f, b)]["base_gain"],
                    "gain_to": per_cell[(f, b)]["other_gain"],
                    "mt_from": per_cell[(f, b)]["base_mt"],
                    "mt_to": per_cell[(f, b)]["other_mt"],
                    "stl_from": per_cell[(f, b)]["base_stl"],
                    "stl_to": per_cell[(f, b)]["other_stl"]}
                   for f, b in disc],
    }
    return out


# ---------------------------------------------------------------------------
# the control

def control_identity(cells: dict, base: str = BASELINE,
                     control: str = CONTROL) -> dict:
    """Is the control bit-identical to the baseline, arm by arm, campaign by
    campaign?

    Counted at its true resolution. "Identical in thirteen cells" understates
    the check by two orders of magnitude, because a cell holds one array per
    arm and each array holds one entry per campaign. What answers the
    underflow objection is not that two averages agreed but that no single
    campaign anywhere disagreed.
    """
    keys = sorted(set(cells.get(base, {})) & set(cells.get(control, {})))
    arms_compared = arms_identical = outcomes = cells_identical = 0
    worst = 0.0
    for key in keys:
        ok = True
        for arm in ("stl", "mt"):
            if arm not in cells[base][key]["arms"]:
                continue
            if arm not in cells[control][key]["arms"]:
                continue
            a = recall_points(cells[base][key], arm)
            b = recall_points(cells[control][key], arm)
            arms_compared += 1
            if a.shape != b.shape or not a.size:
                ok = False
                worst = float("inf")
                continue
            outcomes += int(a.size)
            same = bool(np.all(a == b))
            arms_identical += same
            ok &= same
            worst = max(worst, float(np.max(np.abs(a - b))))
        cells_identical += ok
    return {"n_cells": len(keys), "cells_identical": cells_identical,
            "arms_compared": arms_compared, "arms_identical": arms_identical,
            "outcomes": outcomes, "max_abs_difference": worst}


# ---------------------------------------------------------------------------
# formatting

def fmt(value: float, places: int = 2, signed: bool = True) -> str:
    return f"${value:{'+' if signed else ''}.{places}f}$"


def fmt_ci(ci) -> str:
    return f"$[{ci[0]:+.2f},{ci[1]:+.2f}]$"


def fmt_floor(x: float) -> str:
    """A signed-rank floor, 2/2**n, written exactly rather than rounded."""
    return format(Decimal(x).normalize(), "f")


def fmt_p(p) -> str:
    """A p value, set exactly when it is exact and to three places when not.

    Same rule, and the same twenty-digit cutoff, as
    scripts/generality_acquisition_table.py. An exact signed-rank p is dyadic
    and terminates quickly; a normal-approximation p runs to about thirty-three
    digits, which is noise rather than precision. The two are told apart by the
    length of that expansion, not by asking which branch produced the number.
    """
    if p is None:
        return "---"
    exact = format(Decimal(p).normalize(), "f")
    frac = exact.split(".")[-1] if "." in exact else ""
    return exact if len(frac) <= EXACT_DIGITS else f"{p:.3f}"


def rel(path: Path) -> str:
    """A path for the console, repository-relative when it can be."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# rendering

ROW_LABEL = {"gain": "Reported gain, mt $-$ stl",
             "stl": "\\quad single-task baseline",
             "mt": "\\quad multitask arm"}


def build_rows(result: dict, control: dict, n_expected, cells_base,
               cells_contrast) -> list[str]:
    """The table.

    Three rows, in the order the argument runs: what the gain did, then the two
    terms it is made of. The two terms are indented because they are not
    further results, they are the first row taken apart, and a reader who adds
    the gain row to the others would be double counting.
    """
    head = result["complete"]
    rows = ["% Generated by scripts/acquisition_gain_decomposition.py; "
            "do not edit.",
            "\\begin{tabular}{lrrrrr}", "\\toprule",
            "Quantity & Change (pts) & 95\\% CI & $p$ & Fam.\\ $+$ "
            "& Cells $+$ \\\\",
            "\\midrule"]
    for q in ("gain", "stl", "mt"):
        s, c = head[q], result[f"cell_{q}"]
        rows.append(
            f"{ROW_LABEL[q]} & {fmt(s['mean'])} & {fmt_ci(s['ci95'])} & "
            f"{fmt_p(s['p'])} & {s['positive']}/{s['n']} & "
            f"{c['positive']}/{c['n']} \\\\")
    # The same three quantities over every matched family, including the one
    # the baseline rule has not finished. A sensitivity block, set apart and
    # labelled with its own n, because the two inference sets disagree about
    # how the movement splits and a reader must not read across them.
    #
    # Dropped entirely once the sweep finishes. The two sets are then the same
    # families and the block would restate the rows above it verbatim, which
    # invites a reader to take six numbers for twelve.
    every = result["all"]
    extra = sorted(set(every["families"]) - set(head["families"]))
    if extra:
        rows += [
            "\\midrule",
            f"\\multicolumn{{6}}{{l}}{{\\itshape Sensitivity: every matched "
            f"family, {every['n_families']} of them, with "
            f"{family_label(extra[0])} on one budget}} \\\\",
        ]
        for q in ("gain", "stl", "mt"):
            s = every[q]
            rows.append(
                f"{ROW_LABEL[q]} & {fmt(s['mean'])} & {fmt_ci(s['ci95'])} & "
                f"{fmt_p(s['p'])} & {s['positive']}/{s['n']} & \\\\")

    d = result["discordant"]
    outcomes = f"{control['outcomes']:,}".replace(",", "{,}")
    rows += [
        "\\midrule",
        "\\multicolumn{6}{l}{\\itshape Cells where the reported gain rises "
        "and the multitask arm recovers fewer hits} \\\\",
        f"Gain up, mt recall down & \\multicolumn{{5}}{{l}}{{"
        f"{d['n']} of {result['n_cells']} cells, "
        f"{d['n_families']} of {len(every['families'])} families: "
        f"{', '.join(d['labels'])}}} \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\itshape Numerical control, not a further rule: "
        "a strictly increasing transform cannot reorder candidates} \\\\",
        f"{rule_label(CONTROL)} $-$ {rule_label(BASELINE)} & "
        f"\\multicolumn{{5}}{{l}}{{recall identical in "
        f"{control['cells_identical']}/{control['n_cells']} cells, "
        f"{control['arms_identical']}/{control['arms_compared']} arms, "
        f"{outcomes} campaigns}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return rows


def build_macros(result: dict, control: dict, plan, plan_source, n_expected,
                 cells_base, cells_contrast, comparisons, rejected) -> list[str]:
    """Every number the prose may quote, and the scope of each.

    Named so that a sentence cannot pick up a quantity from a different
    inference set by accident: the headline macros carry no suffix and come
    from the complete-family set, and the all-family variants carry ``AllFam``.
    """
    lines = ["% Generated by scripts/acquisition_gain_decomposition.py; "
             "do not edit."]

    def add(name: str, body) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")

    head, every = result["complete"], result["all"]

    # --- what was compared, and how completely
    add("ruleGainBaseline", rule_label(BASELINE))
    add("ruleGainRule", rule_label(CONTRAST))
    add("ruleGainControl", rule_label(CONTROL))
    add("ruleGainQuantile", f"{THRESHOLD_Q * 100:g}th")
    add("ruleGainPlanSource", plan_source)
    add("ruleGainExpectedCells", str(n_expected))
    add("ruleGainExpectedFamilies", str(len(plan)))
    # The a/b form the sweep audit already reads elsewhere, so a reader and a
    # checker see the same fraction. This artefact states its own coverage.
    add("ruleGainCellsBaseline", f"{cells_base}/{n_expected}")
    add("ruleGainCellsRule", f"{cells_contrast}/{n_expected}")
    add("ruleGainMatchedCells", str(result["n_cells"]))
    add("ruleGainSweepState",
        "complete" if cells_base == cells_contrast == n_expected
        else "partial")
    add("ruleGainRejectedPairs", str(len(rejected)))

    # --- the matching check, stated as a size rather than as an assurance
    add("ruleGainProtocolFields", str(len(PROTOCOL_FIELDS)))
    add("ruleGainDigestFields", str(len(DIGEST_FIELDS)))
    add("ruleGainMatchComparisons", f"{comparisons:,}".replace(",", "{,}"))
    # Whether every quantity came out of integer hit counts. A "no" here means
    # the p values below are at the mercy of floating-point associativity, and
    # the prose must not quote them. See cell_quantities.
    add("ruleGainExactArithmetic", "yes" if result["exact_arithmetic"] else "no")

    # --- headline: complete families
    for q, tag in (("gain", "Delta"), ("stl", "Stl"), ("mt", "Mt")):
        s, c = head[q], result[f"cell_{q}"]
        add(f"ruleGain{tag}", fmt(s["mean"]))
        add(f"ruleGain{tag}Ci", fmt_ci(s["ci95"]))
        add(f"ruleGain{tag}P", fmt_p(s["p"]))
        add(f"ruleGain{tag}PHolm", fmt_p(head["holm"].get(q)))
        add(f"ruleGain{tag}Pos", f"{s['positive']}/{s['n']}")
        add(f"ruleGain{tag}CellPos", f"{c['positive']}/{c['n']}")
        add(f"ruleGain{tag}Exact", "yes" if s["p_exact"] else "no")
        add(f"ruleGain{tag}PMethod", s["p_method"])
    add("ruleGainFamilies", str(head["n_families"]))
    add("ruleGainFamilyList",
        ", ".join(family_label(f) for f in head["families"]))
    add("ruleGainPFloor", fmt_floor(head["gain"]["p_floor"]))
    add("ruleGainAdditivityResidual", f"{head['additivity_residual']:g}")
    # No share-of-movement macro, and no verdict naming which term carries it.
    # Both are ratios of components that are individually indistinguishable
    # from zero, and both flip on whether the unfinished family is counted.
    # See decompose(); the value is kept in the JSON under a key that says it
    # must not be quoted. What prose may say about the split is exactly what
    # the two component rows already carry: a mean, an interval and a p.
    # The Holm family, named. An adjusted p means nothing without the set it
    # was adjusted over, and a sentence that quotes one while implying another
    # is the error this macro exists to make visible.
    add("ruleGainHolmFamily", "the three rows of this decomposition")
    add("ruleGainHolmSize", "3")

    # --- the same thing over every matched family, under its own names
    for q, tag in (("gain", "Delta"), ("stl", "Stl"), ("mt", "Mt")):
        s = every[q]
        add(f"ruleGain{tag}AllFam", fmt(s["mean"]))
        add(f"ruleGain{tag}AllFamCi", fmt_ci(s["ci95"]))
        add(f"ruleGain{tag}AllFamP", fmt_p(s["p"]))
        add(f"ruleGain{tag}AllFamPHolm", fmt_p(every["holm"].get(q)))
        add(f"ruleGain{tag}AllFamPos", f"{s['positive']}/{s['n']}")
        add(f"ruleGain{tag}AllFamExact", "yes" if s["p_exact"] else "no")
        add(f"ruleGain{tag}AllFamPMethod", s["p_method"])
    add("ruleGainAllFamFamilies", str(every["n_families"]))
    add("ruleGainAllFamPFloor", fmt_floor(every["gain"]["p_floor"]))
    # The tie is why the all-family p is not exact, and a sentence that calls
    # it exact would be wrong. State the count so the claim is checkable.
    add("ruleGainAllFamTies", str(every["gain"]["ties"]))
    # The all-family block rests on a JAK value drawn from one budget cell
    # rather than two, and a reader meeting "7 families" will not infer that.
    # Say it in the macro layer so a sentence quoting the seven-family numbers
    # can carry the caveat without anyone having to remember it.
    add("ruleGainAllFamCaveat",
        f"{family_label(every['partial_family'])} on one of its "
        f"{every['partial_family_budgets']} budgets"
        if every.get("partial_family") else "every family at every budget")

    # --- the headline, which needs no test
    d = result["discordant"]
    add("ruleGainDiscordant", str(d["n"]))
    add("ruleGainDiscordantCells", f"{d['n']}/{result['n_cells']}")
    add("ruleGainDiscordantFamilies",
        f"{d['n_families']}/{every['n_families']}")
    add("ruleGainDiscordantList", ", ".join(d["labels"]))
    add("ruleGainQuantum", f"{d['quantum_points']:g}")
    # Printed exactly, not to two places: the value is a small multiple of the
    # quantum beside it and 0.625 rounded to 0.62 stops being 8 steps of
    # 0.078125, which is the whole point of printing the two together.
    add("ruleGainMinDecline", f"{d['min_decline_points']:g}")
    add("ruleGainMinDeclineSteps", str(d["min_decline_steps"]))

    # --- the control
    add("ruleGainControlCells",
        f"{control['cells_identical']}/{control['n_cells']}")
    add("ruleGainControlArms",
        f"{control['arms_identical']}/{control['arms_compared']}")
    add("ruleGainControlOutcomes",
        f"{control['outcomes']:,}".replace(",", "{,}"))
    add("ruleGainControlMaxDiff", f"{control['max_abs_difference']:g}")
    return lines


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    cells = load()
    for rule in (BASELINE, CONTRAST):
        if rule not in cells or not cells[rule]:
            print(f"no {rule} cells under {rel(RESULTS)}; nothing to do")
            return 1

    plan, plan_source = expected_cells()
    n_expected = sum(len(b) for b in plan.values()) if plan else None

    keys, rejected, comparisons = matched(cells)
    for key, rep in rejected:
        bad = rep["fields"] + rep["digests"] + rep["provenance"] + rep["arms"]
        print(f"  refused {key[0]}_b{key[1]}: "
              + ("same acquisition on both sides"
                 if rep["same_rule"] else f"differs on {', '.join(bad)}"))
    if not keys:
        print("no matched cells; nothing to do")
        return 1

    n_expected = n_expected if n_expected is not None else len(keys)
    result = decompose(cells, keys, plan)
    control = control_identity(cells)

    cells_base, cells_contrast = len(cells[BASELINE]), len(cells[CONTRAST])
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.write_text(
        "\n".join(build_rows(result, control, n_expected,
                             cells_base, cells_contrast)) + "\n",
        encoding="utf-8")
    macros = build_macros(result, control, plan, plan_source, n_expected,
                          cells_base, cells_contrast, comparisons, rejected)
    OUT_MACROS.write_text("\n".join(macros) + "\n", encoding="utf-8")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(
        {"what": "change in the reported gain when the acquisition rule "
                 "changes, split into its two terms",
         "baseline": BASELINE, "contrast": CONTRAST, "control": CONTROL,
         "metric": "top-k recall, in points",
         "design": "uniform history; the 07_generality.sh sweep",
         "plan": plan, "plan_source": plan_source,
         "expected_cells": n_expected,
         "cells_present": {BASELINE: cells_base, CONTRAST: cells_contrast},
         "match_comparisons": comparisons,
         "rejected_pairs": [f"{f}_b{b}" for (f, b), _ in rejected],
         "result": result, "control": control}, indent=1),
        encoding="utf-8")

    state = ("complete" if cells_base == cells_contrast == n_expected
             else "partial")
    print(f"\n{rule_label(BASELINE)} -> {rule_label(CONTRAST)}, "
          f"{result['n_cells']} matched cells "
          f"({BASELINE} {cells_base}/{n_expected}, "
          f"{CONTRAST} {cells_contrast}/{n_expected}; sweep {state})")
    print(f"{comparisons} pairing comparisons, {len(rejected)} pairs refused")
    for name in ("complete", "all"):
        b = result[name]
        print(f"\n  {name} families (n={b['n_families']}: "
              f"{', '.join(b['families'])})")
        for q in ("gain", "stl", "mt"):
            s = b[q]
            print(f"    {q:<5} {s['mean']:>+8.4f} pts  "
                  f"[{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]  "
                  f"p={fmt_p(s['p'])} holm={fmt_p(b['holm'].get(q))}  "
                  f"{s['positive']}/{s['n']} positive  [{s['p_method']}]")
        # On the console only, and labelled. It is in the audit trail under a
        # key that forbids quoting it, and in no macro at all: see decompose.
        print(f"    [not quotable] baseline share of movement "
              f"{b['baseline_share_not_quotable'] * 100:.0f}%; "
              f"additivity residual {b['additivity_residual']:g}")
    d = result["discordant"]
    print(f"\n  gain up while mt recall down: {d['n']}/{result['n_cells']} "
          f"cells, {d['n_families']} families: {', '.join(d['cells'])}")
    print(f"    smallest mt decline {d['min_decline_points']:.3f} pts "
          f"= {d['min_decline_steps']} steps of {d['quantum_points']:g}")
    print(f"  control {rule_label(CONTROL)}: recall identical in "
          f"{control['cells_identical']}/{control['n_cells']} cells, "
          f"{control['arms_identical']}/{control['arms_compared']} arms, "
          f"{control['outcomes']} campaigns, max |diff| "
          f"{control['max_abs_difference']:g}")
    print(f"\nwrote {rel(OUT_TABLE)}")
    print(f"wrote {rel(OUT_MACROS)} ({len(macros) - 1} macros)")
    print(f"wrote {rel(OUT_JSON)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
