"""Does the multitask gain survive a change of acquisition rule?

    python scripts/acquisition_scan_table.py

Reviewer 3 asked to see "the acquisition function as a parameter to be
adjusted in the experiments". The sharpest reading of that is an objection: if
the multitask arm beats the single-task arm only under Expected Improvement,
the gain is a property of one scoring rule rather than of the surrogate, and
the paper's controls are answering the wrong question.

This reads the acquisition scan already on disk and answers it. The scan holds
``results/acq_<family>_b<budget>_<rule>.json`` for the six families the window
grid runs, at two budgets each, under four fixed rules besides EI and three
meta-arms. EI itself is not re-run: ``results/win_<family>_b<budget>.json``
holds it at the same repeats, the same batch and the same withheld history, so
it is already paired campaign for campaign. :func:`ei_partners` checks that
pairing against each artefact's own metadata rather than trusting the filename,
and refuses a partner whose protocol differs.

WHAT VARIES AND WHAT DOES NOT. Only the acquisition rule changes. The block,
the budget, the batch size, the initial design, the history draw, ``k``, the
surrogate pair and the seeds are the same in every cell, so a difference
between two rows is the rule and nothing else.

THE UNIT OF INFERENCE. As in ``scripts/family_inference_audit.py``, a cell's
campaigns share a library, a history draw and an initial design, so they are
not independent observations of "does coupling help on a new protein family".
Each cell is reduced to its mean, the two budgets of a family are averaged,
and every interval and test below is computed over the resulting family-level
vector. The Wilcoxon signed-rank test cannot return less than ``2/2**n``
however large the effect, which is 0.031 at six families, so the floor is
emitted beside every p and the sign count carries the weight.

THE META-ARMS ARE NOT ACQUISITION RULES. ``oracle`` reads the true values and
picks, each round, whichever portfolio member's own batch has the best mean
true value; it is a hindsight ceiling and not an achievable policy. ``switch_rr``
and ``switch_random`` walk the same portfolio on a round-robin or a uniform
draw and use no information at all. They are reported because a gain that
survives even an uninformed switching schedule is harder to attribute to any
one rule, not because any of them is a method.

Emits ``report/generated/table_acquisition_scan.tex`` and
``report/generated/macros_acquisition.tex``, plus
``results/acquisition_scan.json`` as the audit trail.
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

from molbo.acquisition import ACQUISITIONS  # noqa: E402

RESULTS = ROOT / "results"
OUT_TABLE = ROOT / "report" / "generated" / "table_acquisition_scan.tex"
OUT_MACROS = ROOT / "report" / "generated" / "macros_acquisition.tex"
OUT_JSON = RESULTS / "acquisition_scan.json"

SCAN_GLOB = "acq_*.json"
EI_GLOB = "win_*.json"
MAIN_GLOB = "win32_*.json"
UNDERFLOW_GLOB = "ei_underflow_*.json"

RULE_LABEL = {
    "ei": "EI",
    "ucb": "UCB",
    "pi": "PI",
    "greedy": "greedy",
    "ts": "Thompson",
    "oracle": "oracle ceiling",
    "switch_rr": "round robin",
    "switch_random": "random switch",
}
"""Display names only. Which rules exist is read off the artefacts; a rule
absent from this dict renders under its own key rather than disappearing."""

LATE_FAMILY = "cathepsin"

# Longest decimal expansion still set exactly by fmt_p. A dyadic k/2**m has
# exactly m fractional digits, so an exact signed-rank value has at most n-1;
# a normal-approximation p runs to about thirty-three. See fmt_p.
EXACT_DIGITS = 20
"""The seventh family, added during revision after the scan first ran at six.

Named here for one purpose: the signed-rank floor is 2/2**n, so going from six
families to seven halves it from 0.0312 to 0.0156 and halves the Holm-adjusted
floor over two contrasts from 0.0625 to 0.0312. The second clears 0.05 and the
first cannot, so a result can become significant on the arrival of a seventh
family without the effect growing at all. The macros below recompute the
headline without this family so the prose can say which of the two happened
instead of leaving the reader to assume the flattering one.

If the family is absent the macros are not emitted and any prose using them
fails to build, which is the loud failure rather than the quiet one.
"""

FAMILY_LABEL = {"cyp": "CYP", "dpp": "DPP", "hdac": "HDAC",
                "jak": "JAK", "mmp": "MMP", "pi3k": "PI3K",
                "cathepsin": "cathepsin"}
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
# loading

def load_scan() -> dict[tuple[str, int], dict[str, dict]]:
    """``{(family, budget): {rule: artefact}}`` from the stored scan."""
    cells: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    for path in sorted(RESULTS.glob(SCAN_GLOB)):
        m = re.match(r"acq_([a-z0-9]+)_b(\d+)_(\w+)\.json$", path.name)
        if not m:
            continue
        art = json.loads(path.read_text(encoding="utf-8"))
        art["_path"] = path.name
        cells[(m.group(1), int(m.group(2)))][m.group(3)] = art
    return dict(cells)


def protocol(art: dict) -> tuple:
    """The settings two artefacts must share before they may be compared."""
    return (art.get("repeats"), art.get("batch"), art.get("k"),
            art.get("history"), art.get("history_cluster"),
            bool(art.get("history_excludes_top")), art.get("n_pool"),
            tuple(sorted(art.get("per_target", {}))))


def ei_partners(cells: dict) -> tuple[dict, list[str]]:
    """The EI artefact for each scan cell, or a note saying why there is none.

    EI was run before the scan, under the window grid's own driver, so the
    pairing is a claim about two files and has to be checked. A partner is
    accepted only when every element of :func:`protocol` matches and the two
    hold the same number of campaigns; anything else is reported rather than
    quietly dropped, because a missing EI row turns the whole comparison into
    a set of rules with no reference.
    """
    found, notes = {}, []
    by_key: dict[tuple[str, int], list] = defaultdict(list)
    for path in sorted(RESULTS.glob(EI_GLOB)):
        art = json.loads(path.read_text(encoding="utf-8"))
        if art.get("acquisition") != "ei":
            continue
        by_key[(art.get("family"), art.get("budget"))].append((path, art))
    for key, by_rule in sorted(cells.items()):
        reference = next(iter(by_rule.values()))
        want = protocol(reference)
        n_want = len(reference["arms"]["mt"]["auc"])
        hits = [(p, a) for (p, a) in by_key.get(key, [])
                if protocol(a) == want
                and len(a["arms"]["mt"]["auc"]) == n_want]
        if not hits:
            notes.append(f"{key[0]} b{key[1]}: no EI artefact matches the "
                         f"scan's protocol {want}")
            continue
        if len(hits) > 1:
            notes.append(f"{key[0]} b{key[1]}: {len(hits)} EI artefacts match; "
                         f"took {hits[0][0].name}")
        art = hits[0][1]
        art["_path"] = hits[0][0].name
        found[key] = art
    return found, notes


def main_grid_size(cells: dict) -> dict | None:
    """The repeats and campaigns per cell of the grid this scan is weaker than.

    The power caveat is a comparison, so both halves of it are read off disk.
    Typing "32" into the prose would go stale the day the main grid is re-run
    at another size, and nothing would flag it.
    """
    for path in sorted(RESULTS.glob(MAIN_GLOB)):
        art = json.loads(path.read_text(encoding="utf-8"))
        if (art.get("family"), art.get("budget")) not in cells:
            continue
        if "mt" not in art.get("arms", {}):
            continue
        return {"repeats": art["repeats"],
                "campaigns_per_cell": len(art["arms"]["mt"]["auc"]),
                "source": path.name}
    return None


def load_underflow() -> list[dict]:
    out = []
    for path in sorted(RESULTS.glob(UNDERFLOW_GLOB)):
        d = json.loads(path.read_text(encoding="utf-8"))
        d["_path"] = path.name
        out.append(d)
    return out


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


def auc_delta(art: dict) -> float:
    """The artefact's own ``delta_vs_stl``: mean paired AUC difference."""
    return float(art["arms"]["mt"]["delta_vs_stl"])


def to_families(cells: dict[tuple[str, int], float]) -> dict[str, float]:
    """Budget cells to one value per family. Two budgets of one family are not
    independent, so they are averaged rather than counted twice."""
    agg = defaultdict(list)
    for (family, _budget), value in cells.items():
        agg[family].append(value)
    return {f: float(np.mean(v)) for f, v in sorted(agg.items())}


def summarize(values) -> dict:
    """Mean, Student-t 95% interval and two-sided Wilcoxon on n-1 df."""
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    mean = float(x.mean())
    sem = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    half = float(student_t.ppf(0.975, n - 1) * sem) if n > 1 else 0.0
    zeros = int((x == 0).sum())
    nz = np.abs(x[x != 0])
    ties = int(len(nz) - len(np.unique(nz)))
    if not np.any(x != 0):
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


# ---------------------------------------------------------------------------
# rendering

def macro_name(rule: str) -> str:
    """``switch_rr`` to ``SwitchRr``, so a macro can be built from a rule."""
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


def fmt_p(p: float) -> str:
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


def build_rows(records: list[dict], fixed: list[str], meta: list[str]) -> list[str]:
    by_rule = {r["rule"]: r for r in records}
    rows = ["% Generated by scripts/acquisition_scan_table.py; do not edit.",
            "\\begin{tabular}{lrrrrrr}", "\\toprule",
            "Rule & stl & mt & Gain (pts) & 95\\% CI & Cells & $p$ \\\\",
            "\\midrule"]

    def line(rule: str) -> str:
        r = by_rule[rule]
        return (f"{rule_label(rule)} & "
                f"{r['stl_recall'] * 100:.1f} & {r['mt_recall'] * 100:.1f} & "
                f"{fmt(r['family']['mean'])} & {fmt_ci(r['family']['ci95'])} & "
                f"{r['cells_positive']}/{r['n_cells']} & "
                f"{fmt_p(r['family']['p'])} \\\\")

    for rule in fixed:
        rows.append(line(rule))
    if meta:
        rows.append("\\midrule")
        rows.append("\\multicolumn{7}{l}{\\itshape "
                    "Portfolio meta-arms, not acquisition rules} \\\\")
        for rule in meta:
            rows.append(line(rule))
    rows.append("\\bottomrule")
    rows.append("\\end{tabular}")
    return rows


def build_macros(records, fixed, meta, cells, families, scan_meta,
                 underflow, main_grid) -> list[str]:
    by_rule = {r["rule"]: r for r in records}
    lines = ["% Generated by scripts/acquisition_scan_table.py; do not edit."]

    def add(name: str, body: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")

    add("acqScanCells", str(len(cells)))
    add("acqScanFamilies", str(len(families)))
    add("acqScanFamilyList", ", ".join(family_label(f) for f in families))
    add("acqScanRepeats", str(scan_meta["repeats"]))
    add("acqScanCampaigns", str(scan_meta["campaigns_per_cell"]))
    add("acqScanTargets", str(scan_meta["targets_per_cell"]))
    add("acqScanBatch", str(scan_meta["batch"]))
    add("acqScanTopK", str(scan_meta["k"]))
    add("acqScanFixedRules", str(len(fixed)))
    add("acqScanMetaRules", str(len(meta)))
    if main_grid is not None:
        add("acqScanMainRepeats", str(main_grid["repeats"]))
        add("acqScanMainCampaigns", str(main_grid["campaigns_per_cell"]))
    add("acqScanPFloor", fmt_floor(records[0]["family"]["p_floor"]))
    # Two confirmatory contrasts Holm-adjusted: the smallest attainable p is
    # twice the floor. At six families that is 0.0625 and nothing can clear
    # 0.05 however large the effect; at seven it is 0.0312 and the bar is
    # reachable. Emitted so the prose states the limit as arithmetic rather
    # than asserting it from whichever n the scan happens to hold.
    add("acqScanHolmFloor", fmt_floor(2 * records[0]["family"]["p_floor"]))

    # The headline without the late seventh family, so the prose can attribute
    # a change in significance to the effect or to the floor, not to both.
    ei = by_rule.get("ei")
    if ei is not None and LATE_FAMILY in ei["family_values"]:
        without = {f: v for f, v in ei["family_values"].items()
                   if f != LATE_FAMILY}
        if len(without) >= 2:
            s = summarize(without.values())
            add("acqScanExLateFamily", family_label(LATE_FAMILY))
            add("acqScanExLateFamilies", str(len(without)))
            add("acqScanExLateGain", fmt(s["mean"]))
            add("acqScanExLateCi", fmt_ci(s["ci95"]))
            add("acqScanExLateP", fmt_p(s["p"]))
            add("acqScanExLatePMethod", s["p_method"])
            add("acqScanExLatePFloor", fmt_floor(s["p_floor"]))
            add("acqScanExLateHolmFloor", fmt_floor(2 * s["p_floor"]))
            add("acqScanLateFamilyValue",
                fmt(ei["family_values"][LATE_FAMILY]))

    for rule in fixed + meta:
        r = by_rule[rule]
        tag = macro_name(rule)
        add(f"acqScanGain{tag}", fmt(r["family"]["mean"]))
        add(f"acqScanCi{tag}", fmt_ci(r["family"]["ci95"]))
        add(f"acqScanP{tag}", fmt_p(r["family"]["p"]))
        add(f"acqScanPMethod{tag}", r["family"]["p_method"])
        add(f"acqScanPos{tag}", f"{r['family']['positive']}/{r['family']['n']}")
        add(f"acqScanCellPos{tag}", f"{r['cells_positive']}/{r['n_cells']}")
        add(f"acqScanAuc{tag}", fmt(r["auc_family"]["mean"], 4))
        add(f"acqScanRecall{tag}", f"${r['mt_recall'] * 100:.1f}$")

    fixed_means = {r: by_rule[r]["family"]["mean"] for r in fixed}
    lo_rule = min(fixed_means, key=fixed_means.get)
    hi_rule = max(fixed_means, key=fixed_means.get)
    add("acqScanGainMin", fmt(fixed_means[lo_rule]))
    add("acqScanGainMax", fmt(fixed_means[hi_rule]))
    add("acqScanGainMinRule", rule_label(lo_rule))
    add("acqScanGainMaxRule", rule_label(hi_rule))

    all_rules = fixed + meta
    # Three counts, not one. The meta-arms are not acquisition rules: the
    # oracle reads the true values and is a ceiling rather than a policy, and
    # the two switching schedules use no information at all. Prose claiming
    # generality over acquisition rules must quote the rules-only count, or
    # it credits the rules with a unanimity three free controls helped carry.
    add("acqScanAllPositive",
        f"{sum(by_rule[r]['family']['mean'] > 0 for r in all_rules)}/{len(all_rules)}")
    add("acqScanRulesPositive",
        f"{sum(by_rule[r]['family']['mean'] > 0 for r in fixed)}/{len(fixed)}")
    add("acqScanMetaPositive",
        f"{sum(by_rule[r]['family']['mean'] > 0 for r in meta)}/{len(meta)}")
    # Range over the rules alone, for the same reason.
    rule_means = [by_rule[r]["family"]["mean"] for r in fixed]
    add("acqScanRulesGainMin", fmt(min(rule_means)))
    add("acqScanRulesGainMax", fmt(max(rule_means)))
    add("acqScanUnanimous",
        f"{sum(by_rule[r]['family']['positive'] == by_rule[r]['family']['n'] for r in all_rules)}"
        f"/{len(all_rules)}")

    # Every fixed rule against EI, paired family by family. The largest
    # absolute shift and the smallest p are what a reader needs to see that no
    # rule parts company with EI.
    diffs = [r for r in records if r.get("vs_ei") is not None
             and r["rule"] in fixed]
    if diffs:
        worst = max(diffs, key=lambda r: abs(r["vs_ei"]["mean"]))
        best_p = min(diffs, key=lambda r: r["vs_ei"]["p"])
        add("acqScanVsEiMax", fmt(worst["vs_ei"]["mean"]))
        add("acqScanVsEiMaxRule", rule_label(worst["rule"]))
        add("acqScanVsEiMaxCi", fmt_ci(worst["vs_ei"]["ci95"]))
        add("acqScanVsEiPMin", fmt_p(best_p["vs_ei"]["p"]))
        add("acqScanVsEiPMinMethod", best_p["vs_ei"]["p_method"])
        add("acqScanVsEiPMinRule", rule_label(best_p["rule"]))
        add("acqScanVsEiSignificant",
            str(sum(r["vs_ei"]["p"] < 0.05 for r in diffs)))
    for rule in fixed + meta:
        r = by_rule[rule]
        if r.get("vs_ei") is None:
            continue
        tag = macro_name(rule)
        add(f"acqScanVsEi{tag}", fmt(r["vs_ei"]["mean"]))
        add(f"acqScanVsEiP{tag}", fmt_p(r["vs_ei"]["p"]))
        add(f"acqScanVsEiPMethod{tag}", r["vs_ei"]["p_method"])

    if underflow:
        rounds = sum(u["rounds"] for u in underflow)
        add("eiUnderflowCells", str(len(underflow)))
        add("eiUnderflowRounds", f"{rounds:,}".replace(",", "{,}"))
        # The same cell can be probed in both history designs, so the label
        # carries the design. Without it two rows of one family read as a
        # repeated entry rather than as two conditions.
        add("eiUnderflowCellList",
            ", ".join(f"{family_label(u['family'])} $b{u['budget']}$ "
                      f"({'withheld' if u['history_excludes_top'] else 'uniform'})"
                      for u in underflow))
        add("eiUnderflowFracMax",
            f"${100 * max(u['frac_zero_max'] for u in underflow):.1f}$")
        add("eiUnderflowZeroRounds",
            str(sum(u["rounds_with_any_zero"] for u in underflow)))
        add("eiUnderflowMinPositive",
            str(min(u["n_positive_min"] for u in underflow)))
        add("eiUnderflowSelected",
            str(sum(u["selected_zero_total"] for u in underflow)))
        add("eiUnderflowBoundary",
            str(sum(u["rounds_boundary_in_zeros"] for u in underflow)))
        add("eiUnderflowDisagree",
            str(sum(u["rounds_logei_disagrees"] for u in underflow)))
        add("eiUnderflowBatch", str(max(u["batch"] for u in underflow)))
        # The probe claims to be re-running the stored campaigns, not similar
        # ones. That claim is checked elementwise against the artefact, and
        # the count is quotable so the prose does not have to assert it.
        checked = [u for u in underflow if u["verified"] is not None]
        add("eiUnderflowVerified",
            f"{sum(bool(u['verified']) for u in checked)}/{len(checked)}")
    return lines


# ---------------------------------------------------------------------------

def main() -> int:
    cells = load_scan()
    if not cells:
        raise SystemExit(f"no {SCAN_GLOB} under {RESULTS}")
    ei, notes = ei_partners(cells)
    for note in notes:
        print(f"  note: {note}")

    scan_rules = sorted({r for by_rule in cells.values() for r in by_rule})
    # The library's own tuple fixes the order of the rules it defines, so the
    # table reads in the same order as `ACQUISITIONS` and a rule added there
    # appears here without this file being touched. EI is a row because the
    # partner artefacts supply it, not because the scan holds it.
    available = set(scan_rules) | ({"ei"} if ei else set())
    fixed = [r for r in ACQUISITIONS if r in available]
    meta = [r for r in scan_rules if r not in fixed]
    families = sorted({f for f, _b in cells})

    reference = next(iter(next(iter(cells.values())).values()))
    scan_meta = {
        "repeats": reference["repeats"], "batch": reference["batch"],
        "k": reference["k"],
        "targets_per_cell": len(reference.get("per_target", {})),
        "campaigns_per_cell": len(reference["arms"]["mt"]["auc"]),
        "history": reference["history"],
        "history_excludes_top": bool(reference["history_excludes_top"]),
    }

    records = []
    fam_recall = {}
    for rule in fixed + meta:
        per_cell, per_cell_auc, mt_rec, stl_rec = {}, {}, [], []
        for key, by_rule in sorted(cells.items()):
            art = ei.get(key) if rule == "ei" else by_rule.get(rule)
            if art is None:
                continue
            per_cell[key] = float(recall_points(art).mean())
            per_cell_auc[key] = auc_delta(art)
            mt_rec.append(art["arms"]["mt"]["recall_mean"])
            stl_rec.append(art["arms"]["stl"]["recall_mean"])
        if not per_cell:
            continue
        fam = to_families(per_cell)
        fam_recall[rule] = fam
        records.append({
            "rule": rule, "n_cells": len(per_cell),
            "cells_positive": int(sum(v > 0 for v in per_cell.values())),
            "cell_values": {f"{f}_b{b}": v for (f, b), v in per_cell.items()},
            "family": summarize(fam.values()),
            "family_values": fam,
            "auc_family": summarize(to_families(per_cell_auc).values()),
            "mt_recall": float(np.mean(mt_rec)),
            "stl_recall": float(np.mean(stl_rec)),
            "vs_ei": None,
        })

    if "ei" in fam_recall:
        base = fam_recall["ei"]
        for rec in records:
            if rec["rule"] == "ei":
                continue
            fam = rec["family_values"]
            shared = sorted(set(fam) & set(base))
            rec["vs_ei"] = summarize([fam[f] - base[f] for f in shared])

    underflow = []
    for probe in load_underflow():
        arms = probe["arms"]
        underflow.append({
            "path": probe["_path"], "family": probe["family"],
            "budget": probe["budget"], "batch": probe["batch"],
            "repeats": probe["repeats"],
            "history_excludes_top": probe.get("history_excludes_top"),
            "verified": probe.get("verification", {}).get("reproduces"),
            "rounds": sum(a["n_rounds"] for a in arms.values()),
            "frac_zero_max": max(a["frac_zero_max"] for a in arms.values()),
            "rounds_with_any_zero": sum(a["rounds_with_any_zero"]
                                        for a in arms.values()),
            "n_positive_min": min(a["n_positive_min"] for a in arms.values()),
            "selected_zero_total": sum(a["selected_zero_total"]
                                       for a in arms.values()),
            "rounds_boundary_in_zeros": sum(a["rounds_boundary_in_zeros"]
                                            for a in arms.values()),
            "rounds_logei_disagrees": sum(a["rounds_logei_disagrees"]
                                          for a in arms.values()),
        })

    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.write_text("\n".join(build_rows(records, fixed, meta)) + "\n",
                         encoding="utf-8")
    main_grid = main_grid_size(cells)
    if main_grid is None:
        print("  note: no main-grid artefact found; the power-comparison "
              "macros are omitted")
    macros = build_macros(records, fixed, meta, cells, families, scan_meta,
                          underflow, main_grid)
    OUT_MACROS.write_text("\n".join(macros) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps(
        {"unit": "family (two budget cells averaged)",
         "metric": "top-k recall, mt minus stl, in points",
         "scan": scan_meta, "main_grid": main_grid, "families": families,
         "fixed_rules": fixed, "meta_rules": meta,
         "ei_partners": {f"{f}_b{b}": a["_path"] for (f, b), a in ei.items()},
         "pairing_notes": notes,
         "records": records, "underflow": underflow}, indent=1),
        encoding="utf-8")

    print(f"\n{'rule':<16}{'gain pts':>10}{'95% CI':>20}{'cells':>8}"
          f"{'fams':>7}{'p':>8}{'floor':>7}")
    for rec in records:
        f = rec["family"]
        ci = f"[{f['ci95'][0]:+.2f},{f['ci95'][1]:+.2f}]"
        print(f"{rule_label(rec['rule']):<16}{f['mean']:>+10.2f}{ci:>20}"
              f"{rec['cells_positive']:>5}/{rec['n_cells']}"
              f"{f['positive']:>4}/{f['n']}{f['p']:>8.3f}{f['p_floor']:>7.3f}")
    for u in underflow:
        design = "withheld" if u["history_excludes_top"] else "uniform"
        print(f"  underflow {u['family']} b{u['budget']} ({design} history): "
              f"{u['rounds']} rounds, "
              f"max {100 * u['frac_zero_max']:.1f}% of candidates at exactly "
              f"0.0, {u['selected_zero_total']} selected at 0.0, "
              f"{u['rounds_logei_disagrees']} rounds where logEI disagrees"
              + ("" if u["verified"] is None
                 else f", reproduces stored artefact: {u['verified']}"))
    print(f"\nwrote {rel(OUT_TABLE)}")
    print(f"wrote {rel(OUT_MACROS)} ({len(macros) - 1} macros)")
    print(f"wrote {rel(OUT_JSON)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
