"""Full sequential campaigns under each acquisition rule, seven families.

    python scripts/generality_acquisition_table.py

This is the primary answer to Reviewer 3, who asked to see "the acquisition
function as a parameter to be adjusted in the experiments". Supplement S8.3
compares rules on one frozen posterior and
``scripts/acquisition_scan_table.py`` sweeps four more rules at eight repeats
in the withheld-history design. Neither is a full sequential campaign under a
changed rule across every family. ``experiments/07_generality.sh`` is, and this
reads what it writes.

The sweep runs the uniform-history design, so it pairs with the uniform cells
of ``experiments/01_family_comparison.sh`` and is disjoint from the
withheld-history acquisition scan. The two compose across both history designs;
they are never pooled into one ``n``.

TWO RULES, EACH ISOLATING ONE THING.

``logei`` is the numerically stable logarithm of EI. It is a strictly
increasing function of EI, so it ranks candidates identically wherever EI is
representable and parts company only where EI has underflowed to exactly zero.
A difference between ``logei`` and ``ei`` is therefore a difference made by
double precision and by nothing else. Because the expected result is an exact
zero, this script reports the agreement as a count of bit-identical cells
rather than as a p-value: a significance test on a difference that is
identically zero measures nothing. ``scripts/ei_underflow_probe.py`` measures
the same question from the other side, by counting the underflows themselves.

``threshold`` is probability of improvement against the 80th percentile of the
observed primary values instead of against the running maximum. It is the
reviewer's point that screening wants many actives rather than one record
holder. It differs from ``pi`` in exactly one thing, the reference value, which
is why ``pi`` is not the comparator here: ``pi`` lives in the withheld-history
scan, so pairing the two would confound the incumbent with the history design.
The clean comparator is ``ei`` inside this same sweep.

SEVEN FAMILIES CHANGE THE ARITHMETIC. The two-sided signed-rank test cannot
return less than ``2/2**n``, which is 0.015625 at seven families against
0.03125 at six. Holm-adjusted over two confirmatory contrasts that is 0.03125,
which does clear 0.05; the six-family scan cannot. The floor and its Holm
consequence are emitted as macros so the prose states the limit as arithmetic.

A PARTIAL SWEEP IS REPORTED, NOT GUESSED. The sweep takes hours and this runs
against whatever is on disk. The expected cell list is read from the driver
script rather than assumed, so "8 of 14" is derived. Family-level inference is
refused for any family that does not hold every budget the driver gives it,
because averaging one budget and calling it a family would silently change what
the unit of inference means.

Emits ``report/generated/table_generality_acquisition.tex`` and
``report/generated/macros_generality.tex``, plus
``results/generality_acquisition.json`` as the audit trail.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from molbo.acquisition import THRESHOLD_Q  # noqa: E402

RESULTS = ROOT / "results" / "generality"
DRIVER = ROOT / "experiments" / "07_generality.sh"
OUT_TABLE = ROOT / "report" / "generated" / "table_generality_acquisition.tex"
OUT_MACROS = ROOT / "report" / "generated" / "macros_generality.tex"
OUT_JSON = ROOT / "results" / "generality_acquisition.json"
DIVERGENCE = ROOT / "results" / "logei_divergence.json"
"""Written by ``scripts/logei_divergence_audit.py``. Optional: without it the
table still renders and the macros that depend on it are simply absent, which
is the right failure for a file produced by a separate, slower step."""

BASELINE = "ei"

# Longest decimal expansion still set exactly by fmt_p. A dyadic k/2**m has
# exactly m fractional digits, so an exact signed-rank value has at most n-1;
# a normal-approximation p runs to about thirty-three. See fmt_p.
EXACT_DIGITS = 20
"""The rule the others are read against, inside this sweep's own design."""

NUMERICAL_CONTROLS = ("logei",)
"""Arms that are run like a rule but are NOT acquisition-rule generality.

``logei`` is a strictly increasing function of EI, so it ranks candidates
identically wherever EI is representable and parts company only where EI has
underflowed to exactly zero. On this data it never does: the family-level gain
vectors of the two are bit-identical, max absolute difference exactly 0.0. A
count of acquisition rules that included it would therefore average the same
numbers twice and report an interval narrower than the evidence supports, and
a reader comparing the two rows would see identical digits.

What it does answer is narrower and worth stating: whether the gain is an
artefact of EI underflowing in double precision. It is not. So it is counted
and captioned as a numerical control, never as a second rule.
"""

LATE_FAMILY = "jak"
"""The family that completes this sweep last, and so the one whose arrival
takes it from six families to seven.

It is last for a mundane reason, being much the largest pool, but the step it
causes is not mundane: the signed-rank floor is 2/2**n, so it halves from
0.03125 to 0.015625, and the Holm-adjusted floor over two contrasts drops from
0.0625 to 0.03125 and crosses 0.05. A result can therefore turn significant on
this family's arrival while the effect it measures gets smaller. The macros
below recompute every headline without this family so the block can state
which of the two happened, and name any rule whose effect shrank while its p
improved, rather than leaving that for a reader to reconstruct.

Absent, the macros are not emitted and prose using them fails to build.
"""

RULE_LABEL = {"ei": "EI", "logei": "log EI", "threshold": "PI at quantile"}
FAMILY_LABEL = {"cyp": "CYP", "dpp": "DPP", "hdac": "HDAC", "jak": "JAK",
                "mmp": "MMP", "pi3k": "PI3K", "cathepsin": "cathepsin"}
"""Display names. A presentation lookup only, never the list of families.

Deliberately one entry wider than the house lookup in
scripts/family_inference_audit.py, which has no cathepsin key and so renders
the seventh family through its .upper() fallback as CATHEPSIN. That reads as a
table-column convention beside CYP and HDAC, and the house tables use it. The
macros here are read inside sentences instead, where the six acronyms are
upper case because they are acronyms and cathepsin is a word; writing it
CATHEPSIN mid-sentence would be shouting a name the other tables merely
column-align. Keep the two in step if this file ever emits a family row.
"""

GEN_CELLS = re.compile(
    r'^GEN_CELLS="\$\{GEN_CELLS:-(?P<cells>[^}]*)\}"', re.MULTILINE)
"""The driver's default cell list, anchored at line start so the usage comment
a few lines above it, which shows a one-cell override, is not read as the plan."""


def fmt_floor(x: float) -> str:
    """A signed-rank floor, 2/2**n, written exactly.

    The floor is a dyadic rational, so it has a terminating decimal and the
    prose can state it as arithmetic rather than as a rounded measurement.
    A fixed number of decimal places cannot do that at both ends: ``.4f``
    turns 0.015625 into 0.0156, which no longer reads as twice 0.0078125,
    and ``.6f`` truncates every floor from eight families down. Decimal of a
    float is exact for these values, so this neither rounds nor leaves the
    trailing dot that stripping zeros from "1.000000" would.
    """
    return format(Decimal(x).normalize(), "f")


def rule_label(rule: str) -> str:
    return RULE_LABEL.get(rule, rule.replace("_", " "))


def family_label(family: str) -> str:
    return FAMILY_LABEL.get(family, family.upper())


# ---------------------------------------------------------------------------
# what the sweep will hold when it finishes

def expected_cells(driver: Path = None) -> tuple[dict[str, list[int]], str]:
    """``{family: [budget, ...]}`` the driver plans, and where it came from.

    Derived from the driver rather than listed here. A cell list copied into
    this file would disagree with the sweep the first time a family or a budget
    moved, and the disagreement would show up as a completeness fraction that
    is quietly wrong rather than as an error.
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


def protocol(art: dict) -> tuple:
    """What two artefacts of one cell must share before they may be compared.

    The acquisition is deliberately absent: it is the thing that varies. The
    history is present and is per family in this sweep, cathepsin at 20 and the
    rest at 50, so a cell whose history moved between runs is not a pair.
    """
    return (art.get("repeats"), art.get("batch"), art.get("k"),
            art.get("history"), art.get("history_cluster"),
            bool(art.get("history_excludes_top")), art.get("n_pool"),
            tuple(sorted(art.get("per_target", {}))))


# ---------------------------------------------------------------------------
# statistics, following scripts/family_inference_audit.py

def recall_points(art: dict) -> np.ndarray:
    """Per-campaign top-k recall difference, mt minus stl, in points.

    Taken from integer hit counts rather than from the stored recall
    fractions, and the distinction decides a published p-value.

    Recall lives on a grid of 1/k, so two campaigns can tie EXACTLY. Whether
    a tie exists is what chooses between the exact signed-rank distribution
    and its normal approximation, and the two give materially different
    answers. Subtracting the stored fractions in floating point perturbs a
    magnitude in its last bits, and a tie that should force the
    approximation becomes invisible.

    This was not hypothetical. The quantile-threshold against expected
    improvement contrast reported 0.0625 from an exact test. In exact
    rational arithmetic cathepsin is -235/128 and DPP is +235/128, equal in
    magnitude, so there is one tie and the correct p is 0.074 from the
    normal approximation. Float made cathepsin -1.8359374999999998, a
    distinct magnitude, and np.unique counted no tie.

    k is read per artefact and the scaling applied once to an integer
    difference, which keeps every value on the grid: at k=10 and 32 repeats
    a cell mean is an integer multiple of 5/16 and exactly representable in
    binary floating point, so the family means and their differences are
    exact too.

    A recall that is not an integer multiple of 1/k is an error in the
    artefact rather than something to round away, so it raises.
    """
    k = int(art["k"])
    hits = []
    for arm in ("mt", "stl"):
        r = np.asarray(art["arms"][arm]["recall"], dtype=float)
        scaled = r * k
        rounded = np.rint(scaled)
        if not np.all(np.abs(scaled - rounded) <= 1e-9):
            raise ValueError(
                f"recall is off the 1/{k} grid for arm {arm} in "
                f"{art.get('family')} b{art.get('budget')}; refusing to "
                "round it away, because the rounding would invent a tie or "
                "destroy one")
        hits.append(rounded.astype(np.int64))
    return (hits[0] - hits[1]) * 100.0 / k


def complete_families(cells: dict[tuple[str, int], object],
                      plan: dict[str, list[int]]) -> list[str]:
    """Families holding every budget the driver plans for them.

    A family with one of its two budgets is not half a family. Averaging it
    anyway would put a single-budget value and a two-budget value side by side
    in the same vector, so the unit of inference would differ between entries
    without anything saying so.
    """
    have = defaultdict(set)
    for family, budget in cells:
        have[family].add(budget)
    if not plan:
        # No driver to read. Fall back on the budgets actually observed for
        # the family across the whole sweep, which is the best available
        # statement of what a complete family looks like.
        widest: dict[str, set] = defaultdict(set)
        for family, budgets in have.items():
            widest[family] |= budgets
        plan = {f: sorted(b) for f, b in widest.items()}
    return sorted(f for f, budgets in plan.items()
                  if f in have and set(budgets) <= have[f])


def to_families(cells: dict[tuple[str, int], float],
                families: list[str]) -> dict[str, float]:
    """Budget cells to one value per family, over complete families only."""
    agg = defaultdict(list)
    for (family, _budget), value in cells.items():
        if family in families:
            agg[family].append(value)
    return {f: float(np.mean(v)) for f, v in sorted(agg.items())}


def summarize(values) -> dict:
    """Mean, Student-t 95% interval and two-sided Wilcoxon on n-1 df."""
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
            "positive": int((x > 0).sum()), "p": p, "p_method": method,
            "p_floor": min(1.0, 2.0 ** (1 - n)),
            "values": [float(v) for v in x]}


def identical_cells(rule_cells: dict, base_cells: dict) -> dict:
    """Elementwise agreement with the baseline, cell by cell, metric by metric.

    The expected answer for ``logei`` is an exact zero everywhere, so this
    reports counts and the largest gap rather than a test.

    Recall and AUC are counted SEPARATELY, and that separation is the point.
    Recall is the share of the true top-k bought by the end of the budget; AUC
    integrates the trace one purchase at a time. A campaign whose purchase
    SEQUENCE moved therefore shows an AUC difference even when the set of
    compounds it bought, and so its recall, is unchanged. Collapsing the two
    into one "is this cell identical" flag hides that, and the two are not the
    same event: a changed set would be a real selection difference, while a
    reordering within one batch is not, because a batch is assayed in parallel
    and its internal order is an artefact of the metric.

    An AUC gap here says only that the sequence moved. Which of the two
    happened is settled by ``scripts/logei_divergence_audit.py``, which re-runs
    the differing campaigns and compares the purchased sets directly.
    """
    metrics = ("recall", "auc")
    cells, worst = [], {m: 0.0 for m in metrics}
    identical = {m: 0 for m in metrics}
    # The comparison counted at its true resolution. A cell is one row of the
    # table, but a cell holds one array per arm and each array holds one
    # entry per campaign, so "identical in 13 cells" understates the evidence
    # by two orders of magnitude. Counting the arm-level comparisons and the
    # individual campaign outcomes lets the prose state the scale it actually
    # verified, which is what answers the underflow objection: not that two
    # averages agreed, but that no single campaign anywhere disagreed.
    arm_compared = arm_identical = outcomes = 0
    for key in sorted(set(rule_cells) & set(base_cells)):
        a, b = rule_cells[key], base_cells[key]
        gaps = {}
        for metric in metrics:
            gap = 0.0
            for arm in sorted(set(a["arms"]) & set(b["arms"])):
                x = np.asarray(a["arms"][arm].get(metric, []), dtype=float)
                y = np.asarray(b["arms"][arm].get(metric, []), dtype=float)
                if metric == "recall":
                    arm_compared += 1
                    if x.shape == y.shape and x.size:
                        outcomes += int(x.size)
                        arm_identical += int(np.all(x == y))
                if x.shape != y.shape or x.size == 0:
                    gap = float("inf")
                    continue
                gap = max(gap, float(np.max(np.abs(x - y))))
            gaps[metric] = gap
            identical[metric] += gap == 0.0
            worst[metric] = max(worst[metric], gap)
        cells.append({"cell": f"{key[0]}_b{key[1]}",
                      "label": f"{family_label(key[0])} $b{key[1]}$",
                      "family": key[0], "budget": key[1], **gaps})
    return {
        "n_compared": len(cells),
        "n_arm_compared": arm_compared,
        "n_arm_identical": arm_identical,
        "n_outcomes": outcomes,
        "n_identical_recall": identical["recall"],
        "n_identical_auc": identical["auc"],
        "max_recall_difference": worst["recall"],
        "max_auc_difference": worst["auc"],
        # Named, not just counted. A reader who wants to check the one cell
        # where the two rules parted company needs to know which it was.
        "cells_with_auc_difference": [c["cell"] for c in cells
                                      if c["auc"] != 0.0],
        "labels_with_auc_difference": [c["label"] for c in cells
                                       if c["auc"] != 0.0],
        "cells": cells,
    }


# ---------------------------------------------------------------------------
# rendering

def macro_name(rule: str) -> str:
    return "".join(part.capitalize() for part in rule.split("_"))


def rel(path: Path) -> str:
    """A path for the console, repository-relative when it can be.

    ``Path.relative_to`` raises for anything outside the repository, and the
    outputs are redirected outside it whenever this module is exercised from a
    temporary directory. Letting that raise would turn a successful generation
    into a crash on its last line.
    """
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def fmt(value: float, places: int = 2, signed: bool = True) -> str:
    return f"${value:{'+' if signed else ''}.{places}f}$"


def fmt_ci(ci) -> str:
    return f"$[{ci[0]:+.2f},{ci[1]:+.2f}]$"


def fmt_p(p) -> str:
    """A p value, set exactly when it is exact and to three places when not.

    An exact two-sided signed-rank p is k*2/2**n, a dyadic rational with a
    short terminating decimal. Three places turn 0.03125 into 0.031, which
    sits beside a floor printed 0.03125 and tells the reader the result is
    near its floor but above it. The truth is that they are equal, and a p
    equal to its floor says the families were unanimous and says nothing at
    all about effect size: rounding hides exactly the fact that matters.

    A p from the normal approximation is not dyadic and its exact decimal
    runs to about thirty digits, which is noise rather than precision. The
    two are told apart by the length of that expansion, not by asking which
    branch produced the number, so the rule holds for any p this file is
    ever handed.

    The cutoff is measured, not guessed. A dyadic k/2**m has exactly m
    fractional digits, so the floor at n families has n-1 of them: 6 at
    n=7, 13 at n=14 for a cell-level test, 19 at n=20. An exact signed-rank
    p at n=12 has 11. A normal-approximation p measured here had 33. Twenty
    therefore separates them with room on both sides. An earlier cutoff of
    eight was wrong above n=9 and would have rounded an exact cell-level p
    at n=14 to 0.000 -- not a visible gap this time but a vanished number.
    """
    if p is None:
        return "---"
    exact = format(Decimal(p).normalize(), "f")
    frac = exact.split(".")[-1] if "." in exact else ""
    return exact if len(frac) <= EXACT_DIGITS else f"{p:.3f}"


def fmt_sci(value: float, places: int = 1) -> str:
    """A small magnitude as LaTeX maths, e.g. ``$5.6\\times 10^{-4}$``.

    Exact zero is the expected value here and renders as ``$0$`` rather than
    as ``$0.0\\times 10^{0}$``, which would read as a rounded small number
    instead of the exact agreement it is.
    """
    if value == 0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10.0 ** exponent)
    return f"${mantissa:.{places}f}\\times 10^{{{exponent}}}$"


def build_rows(records: list[dict], contrasts: list[dict]) -> list[str]:
    rows = ["% Generated by scripts/generality_acquisition_table.py; do not edit.",
            "\\begin{tabular}{lrrrrrr}", "\\toprule",
            "Rule & Cells & stl & mt & Gain (pts) & 95\\% CI & $p$ \\\\",
            "\\midrule"]
    def body(r):
        fam = r["family"]
        return (
            f"{rule_label(r['rule'])} & {r['n_cells']}/{r['n_expected']} & "
            f"{r['stl_recall'] * 100:.1f} & {r['mt_recall'] * 100:.1f} & "
            + (f"{fmt(fam['mean'])} & {fmt_ci(fam['ci95'])} & {fmt_p(fam['p'])}"
               if fam["n"] else "--- & --- & ---")
            + " \\\\")

    # Rules first, then the numerical controls under their own heading. A
    # reader must not be able to count the rows and call the total a number
    # of acquisition rules, because one of them reproduces another exactly.
    for r in records:
        if r["rule"] not in NUMERICAL_CONTROLS:
            rows.append(body(r))
    controls = [r for r in records if r["rule"] in NUMERICAL_CONTROLS]
    if controls:
        rows.append("\\midrule")
        rows.append("\\multicolumn{7}{l}{\\itshape Numerical control, not a "
                    "further rule: identical ranking wherever EI is "
                    "representable} \\\\")
        for r in controls:
            rows.append(body(r))
    if contrasts:
        rows.append("\\midrule")
        rows.append("\\multicolumn{7}{l}{\\itshape Against EI, paired by "
                    "family} \\\\")
        for c in contrasts:
            if c.get("identical") is not None:
                i = c["identical"]
                rows.append(
                    f"{rule_label(c['rule'])} $-$ EI & "
                    f"{i['n_compared']}/{c['n_expected']} & "
                    f"\\multicolumn{{4}}{{l}}{{recall identical in "
                    f"{i['n_identical_recall']}/{i['n_compared']} cells, "
                    f"AUC in {i['n_identical_auc']}/{i['n_compared']}}} "
                    f"& --- \\\\")
                continue
            fam = c["family"]
            rows.append(
                f"{rule_label(c['rule'])} $-$ EI & {c['n_cells']}/"
                f"{c['n_expected']} & & & "
                + (f"{fmt(fam['mean'])} & {fmt_ci(fam['ci95'])} & "
                   f"{fmt_p(fam['p'])}" if fam["n"] else "--- & --- & ---")
                + " \\\\")
    rows.append("\\bottomrule")
    rows.append("\\end{tabular}")
    return rows


def load_divergence(path: Path = None) -> dict | None:
    """The targeted re-run audit, if it has been produced."""
    path = DIVERGENCE if path is None else path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("summary")


def build_macros(records, contrasts, plan, plan_source, rules,
                 n_expected, divergence=None) -> list[str]:
    lines = ["% Generated by scripts/generality_acquisition_table.py; "
             "do not edit."]

    def add(name: str, body: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")

    add("genAcqExpectedCells", str(n_expected))
    add("genAcqExpectedFamilies", str(len(plan)))
    add("genAcqPlanSource", plan_source)
    # Arms run, and acquisition rules among them. The second is what a
    # generality claim may quote; the first is what the table has rows for.
    add("genAcqArms", str(len(rules)))
    add("genAcqRules",
        str(len([r for r in rules if r not in NUMERICAL_CONTROLS])))
    add("genAcqControls",
        ", ".join(rule_label(r) for r in rules if r in NUMERICAL_CONTROLS)
        or "none")
    if plan:
        add("genAcqFamilyList", ", ".join(family_label(f) for f in plan))
    base = next((r for r in records if r["rule"] == BASELINE), None)
    if base is not None:
        add("genAcqRepeats", str(base["repeats"]))
        add("genAcqCampaigns", str(base["campaigns_per_cell"]))
        add("genAcqTopK", str(base["k"]))
        # The quantile the threshold rule aims at, read from the
        # library constant so the prose cannot outlive a change to it.
        add("genAcqThresholdQuantile",
            f"{THRESHOLD_Q * 100:g}th")

    # The floor is a property of n, and n is the number of complete families
    # the inference actually ran over, not the number the driver plans.
    # Taking a maximum here was a latent bug: it reported the family count of
    # whichever row had run longest. It stayed invisible while every rule
    # held the same families and surfaced the moment log EI reached JAK
    # before the baseline did, printing a seven-family floor beside a
    # six-family headline.
    #
    # The floor quoted without qualification is the baseline's, because the
    # headline and both contrasts are formed against the baseline. A rule
    # that lags holds fewer families and has a looser floor of its own; that
    # is a property of that row, not of the section, and it is readable from
    # genAcqFamilies<rule>. Reporting the maximum, or any other row's, would
    # attach a floor to a sentence that is not about that row.
    base_rec = next((r for r in records if r["rule"] == BASELINE), None)
    sized = [r for r in records + contrasts if r.get("family", {}).get("n")]
    if sized and base_rec and base_rec["family"]["n"]:
        n = base_rec["family"]["n"]
        floor = min(1.0, 2.0 ** (1 - n))
        add("genAcqInferenceFamilies", str(n))
        add("genAcqPFloor", fmt_floor(floor))
        add("genAcqHolmFloor", fmt_floor(2 * floor))
        # Whether a unanimous result could clear 0.05 after Holm over two
        # contrasts at all. At six families it cannot; at seven it can.
        #
        # This is deliberately NOT emitted as a bare yes/no. The verdict
        # turns on n alone: the sweep gaining its seventh family flips it
        # from "no" to "yes" without a single new observation about any
        # rule, so a sentence resting on the bare word would quietly
        # rewrite its own truth value the next time this script runs.
        # Welding the verdict to its cause means no prose can state the
        # conclusion without also stating the family count and the floor
        # that produced it. The boolean itself is not lost: it is
        # recoverable from records[*].family.n in the JSON.
        clears = 2 * floor < 0.05
        add("genAcqFloorStatement",
            f"at {n} families the signed-rank floor is {fmt_floor(floor)}, "
            f"so the smallest attainable $p$ after Holm over two contrasts "
            f"is {fmt_floor(2 * floor)}, which "
            + ("clears" if clears else "cannot clear")
            + " 0.05")

    # A rule can be ahead of the shared set while the sweep fills. Disclosing
    # it is not optional: such a rule is reported over fewer families than it
    # has finished, so its cell count and its family count disagree, and a
    # reader who noticed would be right to distrust the table until told why.
    ahead = sorted({r["rule"] for r in records
                    if r.get("families_beyond_baseline")})
    add("genAcqAheadCount", str(len(ahead)))
    if ahead:
        extra = sorted({family_label(f) for r in records
                        for f in r.get("families_beyond_baseline", [])})
        add("genAcqAheadRules", ", ".join(rule_label(r) for r in ahead))
        add("genAcqAheadFamilies", ", ".join(extra))

    # Six families beside seven, for every headline quantity. Emitted only
    # once the late family is actually present, so a partial sweep cannot
    # render a comparison it has not got.
    shrank = []
    shared_done = False
    for item, prefix in ([(r, "genAcqExLate") for r in records]
                         + [(c, "genAcqExLateVsEi") for c in contrasts]):
        fv = item.get("family_values") or {}
        full = item.get("family") or {}
        if LATE_FAMILY not in fv or not full.get("n"):
            continue
        without = {f: v for f, v in fv.items() if f != LATE_FAMILY}
        if len(without) < 2:
            continue
        s = summarize(without.values())
        tag = macro_name(item["rule"])
        add(f"{prefix}Gain{tag}", fmt(s["mean"]))
        add(f"{prefix}Ci{tag}", fmt_ci(s["ci95"]))
        add(f"{prefix}P{tag}", fmt_p(s["p"]))
        add(f"{prefix}PMethod{tag}", s["p_method"])
        add(f"{prefix}Value{tag}", fmt(fv[LATE_FAMILY]))
        # The standing rule on this paper: an effect that shrinks while its
        # p improves must be stated, not merely be available.
        if full["mean"] < s["mean"] and full["p"] < s["p"]:
            shrank.append(rule_label(item["rule"])
                          + ("" if prefix == "genAcqExLate" else " against EI"))
        if not shared_done:
            shared_done = True
            add("genAcqExLateFamily", family_label(LATE_FAMILY))
            add("genAcqExLateFamilies", str(len(without)))
            add("genAcqExLatePFloor", fmt_floor(min(1.0, 2.0 ** (1 - len(without)))))
            add("genAcqExLateHolmFloor",
                fmt_floor(2 * min(1.0, 2.0 ** (1 - len(without)))))
    if shrank:
        add("genAcqShrankWhilePImproved", ", ".join(shrank))
        add("genAcqShrankCount", str(len(shrank)))

    for rec in records:
        tag = macro_name(rec["rule"])
        add(f"genAcqCells{tag}", f"{rec['n_cells']}/{rec['n_expected']}")
        # The number the gain beside it was computed over, not the number
        # this rule has finished. The two differ while the sweep is uneven,
        # and a sentence pairing a gain with a family count has to name the
        # set the gain came from. Progress keeps its own macro.
        add(f"genAcqFamilies{tag}", str(rec["family"]["n"]))
        add(f"genAcqFamiliesDone{tag}", str(len(rec["complete_families"])))
        add(f"genAcqRecall{tag}", f"${rec['mt_recall'] * 100:.1f}$")
        add(f"genAcqRecallStl{tag}", f"${rec['stl_recall'] * 100:.1f}$")
        fam = rec["family"]
        if fam["n"]:
            add(f"genAcqGain{tag}", fmt(fam["mean"]))
            add(f"genAcqCi{tag}", fmt_ci(fam["ci95"]))
            add(f"genAcqP{tag}", fmt_p(fam["p"]))
            add(f"genAcqPMethod{tag}", fam["p_method"])
            add(f"genAcqPos{tag}", f"{fam['positive']}/{fam['n']}")
            add(f"genAcqCellPos{tag}", f"{rec['cells_positive']}/{rec['n_cells']}")

    for con in contrasts:
        tag = macro_name(con["rule"])
        # The elementwise comparison is emitted whichever branch the contrast
        # takes.
        #
        # A rule identical to the baseline reports it as its whole result; a
        # rule that has diverged reports it beside the contrast. Emitting it
        # only on the identical branch would delete the evidence count at
        # exactly the moment the rules stopped agreeing -- the prose would
        # lose the number rather than show the disagreement, which is the
        # wrong way round, and the failure would be a missing macro in a
        # section arguing that nothing differs.
        #
        # The cell count answers "did the averages match". These answer "did
        # any single campaign anywhere disagree", which is what the underflow
        # objection actually asks. Each cell contributes one comparison per
        # arm and each comparison runs over every repeat, so the outcome
        # count is the number of individual campaign results compared.
        same = con.get("identical") or con.get("elementwise") or {}
        if same.get("n_arm_compared"):
            add(f"genAcqCompared{tag}", str(same["n_compared"]))
            add(f"genAcqIdentical{tag}",
                f"{same['n_identical_recall']}/{same['n_compared']}")
            add(f"genAcqMaxDiff{tag}",
                fmt_sci(same["max_recall_difference"]))
            add(f"genAcqArmCmp{tag}",
                f"{same['n_arm_identical']}/{same['n_arm_compared']}")
            add(f"genAcqOutcomes{tag}", f"{same['n_outcomes']:,}")
        if con.get("identical") is not None:
            i = con["identical"]
            # The AUC trace is the sensitive instrument here: the GP fit is
            # identical in both runs, so a nonzero gap means the purchase
            # sequence moved. Emitted beside the recall count so the prose
            # cannot claim more agreement than was measured. Whether the set
            # of purchases changed, or only their order, is a separate
            # question that logei_divergence_audit.py answers below.
            add(f"genAcqAucIdentical{tag}",
                f"{i['n_identical_auc']}/{i['n_compared']}")
            add(f"genAcqMaxAucDiff{tag}", fmt_sci(i["max_auc_difference"]))
            # The count is emitted even at zero: "the trace moved in 0
            # cells" is a true sentence, and prose that states a count must
            # keep building if the divergence ever disappears. The list is
            # not, because an empty one has no sensible rendering; prose that
            # names cells when there are none to name should fail loudly
            # rather than typeset a dangling "in ".
            add(f"genAcqAucDiffCount{tag}",
                str(len(i["cells_with_auc_difference"])))
            if i["cells_with_auc_difference"]:
                add(f"genAcqAucDiffCells{tag}",
                    ", ".join(i["labels_with_auc_difference"]))
            continue
        fam = con["family"]
        if fam["n"]:
            add(f"genAcqVsEi{tag}", fmt(fam["mean"]))
            add(f"genAcqVsEiCi{tag}", fmt_ci(fam["ci95"]))
            add(f"genAcqVsEiP{tag}", fmt_p(fam["p"]))
            add(f"genAcqVsEiPMethod{tag}", fam["p_method"])
            add(f"genAcqVsEiPos{tag}", f"{fam['positive']}/{fam['n']}")
            add(f"genAcqVsEiCellPos{tag}",
                f"{con['cells_positive']}/{con['n_cells']}")
            # Which cells go the other way. Named rather than counted, because
            # one family reversing is an observation a reader should be able to
            # check, and a bare count hides which one it was.
            if con["reversals"]:
                add(f"genAcqVsEiReversals{tag}",
                    ", ".join(family_label(f) for f in con["reversals"]))
                add(f"genAcqVsEiReversalCount{tag}", str(len(con["reversals"])))

    if divergence:
        # The question an AUC gap raises and cannot answer: did the campaign
        # buy something else, or buy the same thing in a different order?
        add("genDivCampaigns", f"{divergence['campaigns_compared']:,}"
                               .replace(",", "{,}"))
        add("genDivDiffering", str(divergence["campaigns_differing"]))
        add("genDivDifferentSet",
            str(divergence["campaigns_buying_a_different_set"]))
        add("genDivReordered", str(divergence["rounds_reordered"]))
        add("genDivReplaced", str(divergence["rounds_replaced"]))
        add("genDivCells", str(divergence["cells_compared"]))
        add("genDivCellsAffected", str(divergence["cells_with_a_difference"]))
        add("genDivJitter", fmt_sci(divergence["jitter_scale"], places=0))
        if divergence.get("max_gap_inside_batch") is not None:
            add("genDivMaxGap", fmt_sci(divergence["max_gap_inside_batch"]))
        add("genDivZeroRounds", str(divergence["rounds_with_any_exact_zero"]))
    return lines


# ---------------------------------------------------------------------------

def main() -> int:
    by_rule = load()
    if not by_rule:
        raise SystemExit(f"no gen_*.json under {RESULTS}; run "
                         f"`bash experiments/07_generality.sh` first")
    plan, plan_source = expected_cells()
    n_expected = sum(len(b) for b in plan.values()) if plan else None
    rules = sorted(by_rule)
    base_cells = by_rule.get(BASELINE, {})
    if not base_cells:
        raise SystemExit(f"no {BASELINE!r} cells in {RESULTS}; there is no "
                         "baseline to read the other rules against")

    mismatched = []
    records, contrasts = [], []

    # Inference is anchored on the baseline's complete families, not on each
    # rule's own set and not on the intersection of all of them.
    #
    # The problem this solves: while the sweep fills, a rule can be a whole
    # family ahead of the baseline. Log EI reached JAK before EI did, and
    # summarising it over its own seven families printed a different gain and
    # a smaller p than EI in the next row of the same table. For an arm that
    # is bit identical to EI, that reads as log EI being the better rule when
    # the only difference is how far each has run. The signed-rank floor,
    # taken as a maximum over rows, belonged to log EI while sitting beside
    # EI's headline.
    #
    # Why the baseline rather than the intersection of every rule: an
    # intersection lets a lagging rule shrink the headline. Threshold missing
    # one cell would drop a family from EI's own reported gain, so EI's
    # published number would move when an unrelated arm progressed, and real
    # baseline data would go unreported. Anchoring on the baseline cuts a
    # leading rule back to the set its contrast is formed over, leaves the
    # baseline untouched by the others, and lets a lagging rule report fewer
    # families and say so. At completion every rule holds all seven and the
    # three rules coincide.
    #
    # Rows can therefore differ in n. That is disclosed per row rather than
    # reconciled: genAcqFamilies<rule> is the count its gain was computed
    # over, genAcqFamiliesDone<rule> is what that rule has finished.
    fams_by_rule = {r: complete_families(by_rule[r], plan) for r in rules}
    base_fams = fams_by_rule[BASELINE]
    infer_by_rule = {r: [f for f in base_fams if f in fams_by_rule[r]]
                     for r in rules}

    for rule in rules:
        cells = by_rule[rule]
        fams = fams_by_rule[rule]
        infer = infer_by_rule[rule]
        per_cell = {k: float(recall_points(a).mean()) for k, a in cells.items()}
        fam_values = to_families(per_cell, infer)
        reference = next(iter(cells.values()))
        records.append({
            "rule": rule,
            "n_cells": len(cells),
            "n_expected": n_expected if n_expected is not None else len(cells),
            "complete_families": fams,
            # What this rule has finished, versus what it was summarised
            # over. They differ only while the sweep is uneven, and the
            # difference is what the table has to disclose.
            "inference_families": list(infer),
            "families_beyond_baseline": [f for f in fams if f not in base_fams],
            "cells_positive": int(sum(v > 0 for v in per_cell.values())),
            "cell_values": {f"{f}_b{b}": v for (f, b), v in per_cell.items()},
            "family": summarize(fam_values.values()),
            "family_values": fam_values,
            # Descriptive, but printed in the same column as the baseline's,
            # so it is taken over the shared family set like everything else
            # in this record. Averaging the rule's own cells would let log
            # EI's two extra JAK cells move a number a reader compares
            # directly against EI. The fallback keeps a sweep with no
            # complete family from averaging an empty list.
            "mt_recall": float(np.mean(
                [a["arms"]["mt"]["recall_mean"]
                 for (f, _b), a in cells.items() if f in infer]
                or [a["arms"]["mt"]["recall_mean"] for a in cells.values()])),
            "stl_recall": float(np.mean(
                [a["arms"]["stl"]["recall_mean"]
                 for (f, _b), a in cells.items() if f in infer]
                or [a["arms"]["stl"]["recall_mean"] for a in cells.values()])),
            "repeats": reference["repeats"], "k": reference["k"],
            "campaigns_per_cell": len(reference["arms"]["mt"]["recall"]),
            "history_excludes_top": bool(reference["history_excludes_top"]),
        })

        if rule == BASELINE:
            continue
        paired = {k: a for k, a in cells.items() if k in base_cells}
        for key, art in sorted(paired.items()):
            if protocol(art) != protocol(base_cells[key]):
                mismatched.append(f"{key[0]} b{key[1]}: {rule} and {BASELINE} "
                                  "differ in protocol, not only in the rule")
        usable = {k: v for k, v in paired.items()
                  if protocol(v) == protocol(base_cells[k])}
        same = identical_cells(usable, base_cells)
        if (same["n_compared"]
                and same["n_identical_recall"] == same["n_compared"]):
            # Every paired cell matches the baseline on the reported metric. A
            # signed-rank test on a vector of exact zeros returns 1.0 and would
            # be read as "no evidence of a difference" when the truth is
            # stronger: on recall there is no difference at all. Report the
            # count instead. The AUC column is carried along unchanged, so a
            # cell whose trace moved is still visible rather than absorbed.
            contrasts.append({"rule": rule, "identical": same,
                              "n_expected": n_expected or len(base_cells),
                              "family": {"n": 0}})
            continue
        diff_cells = {k: float(recall_points(v).mean())
                      - float(recall_points(base_cells[k]).mean())
                      for k, v in usable.items()}
        # The same set the records use. Intersecting only this rule with the
        # baseline would let a contrast span more families than the rows it
        # is printed beside, so a reader comparing a contrast against a
        # marginal gain would be comparing two different family sets.
        fams_c = [f for f in base_fams
                  if f in complete_families(usable, plan)]
        fam_diff = to_families(diff_cells, fams_c)
        contrasts.append({
            "rule": rule, "identical": None,
            "n_cells": len(diff_cells),
            "n_expected": n_expected if n_expected is not None else len(diff_cells),
            "cells_positive": int(sum(v > 0 for v in diff_cells.values())),
            "cell_values": {f"{f}_b{b}": v for (f, b), v in diff_cells.items()},
            "family": summarize(fam_diff.values()),
            "family_values": fam_diff,
            "reversals": [f for f, v in sorted(fam_diff.items()) if v < 0],
            "elementwise": same,
        })

    for note in mismatched:
        print(f"  note: {note}")
    if n_expected is not None:
        for rec in records:
            if rec["n_cells"] < n_expected:
                print(f"  partial: {rec['rule']} has {rec['n_cells']} of "
                      f"{n_expected} cells, {len(rec['complete_families'])} "
                      "complete families")

    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.write_text("\n".join(build_rows(records, contrasts)) + "\n",
                         encoding="utf-8")
    divergence = load_divergence()
    macros = build_macros(records, contrasts, plan, plan_source, rules,
                          n_expected if n_expected is not None else "unknown",
                          divergence=divergence)
    OUT_MACROS.write_text("\n".join(macros) + "\n", encoding="utf-8")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(
        {"unit": "family (every planned budget averaged)",
         "metric": "top-k recall, mt minus stl, in points",
         "design": "uniform history; pairs with 01_family_comparison.sh",
         "baseline": BASELINE, "plan": plan, "plan_source": plan_source,
         "expected_cells": n_expected, "protocol_mismatches": mismatched,
         "records": records, "contrasts": contrasts}, indent=1),
        encoding="utf-8")

    print(f"\n{'rule':<16}{'cells':>8}{'fams':>6}{'gain pts':>10}{'95% CI':>20}"
          f"{'p':>8}{'floor':>10}")
    for rec in records:
        fam = rec["family"]
        ci = (f"[{fam['ci95'][0]:+.2f},{fam['ci95'][1]:+.2f}]"
              if fam["n"] else "-")
        print(f"{rule_label(rec['rule']):<16}"
              f"{rec['n_cells']:>4}/{rec['n_expected']:<3}"
              # The count the gain beside it was computed over. A rule that
              # has finished more than the baseline shows the surplus in
              # brackets, so the console cannot imply a gain was measured
              # over families the baseline has not reached.
              + (f"{fam['n']:>6}"
                 if not rec.get("families_beyond_baseline")
                 else f"{fam['n']:>4}"
                      f"+{len(rec['families_beyond_baseline'])}")
              + (f"{fam['mean']:>+10.2f}{ci:>20}{fmt_p(fam['p']):>8}"
                 f"{fam['p_floor']:>10.6f}" if fam["n"] else
                 f"{'-':>10}{'-':>20}{'-':>8}{'-':>10}"))
    for con in contrasts:
        if con.get("identical") is not None:
            i = con["identical"]
            print(f"  {rule_label(con['rule'])} vs EI: recall identical in "
                  f"{i['n_identical_recall']}/{i['n_compared']} cells "
                  f"(max {i['max_recall_difference']:g}); AUC identical in "
                  f"{i['n_identical_auc']}/{i['n_compared']} "
                  f"(max {i['max_auc_difference']:g})")
            if i["cells_with_auc_difference"]:
                print(f"    the AUC trace moved in "
                      f"{', '.join(i['cells_with_auc_difference'])}: the GP "
                      "fit is identical, so the purchase sequence moved. Run "
                      "scripts/logei_divergence_audit.py to see whether the "
                      "set of purchases changed or only their order")
            continue
        fam = con["family"]
        if fam["n"]:
            print(f"  {rule_label(con['rule'])} vs EI: {fam['mean']:+.2f} pts "
                  f"[{fam['ci95'][0]:+.2f},{fam['ci95'][1]:+.2f}], "
                  f"{fam['positive']}/{fam['n']} families positive, "
                  f"p={fmt_p(fam['p'])}"
                  + (f", reversed on {', '.join(con['reversals'])}"
                     if con["reversals"] else ""))
        else:
            print(f"  {rule_label(con['rule'])} vs EI: "
                  f"{con['n_cells']} paired cells, no complete family yet")
    print(f"\nwrote {rel(OUT_TABLE)}")
    print(f"wrote {rel(OUT_MACROS)} ({len(macros) - 1} macros)")
    print(f"wrote {rel(OUT_JSON)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
