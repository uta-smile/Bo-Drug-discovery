"""Recompute every cross-family statistic in the paper, from the artefacts up.

    python scripts/family_inference_audit.py
    python scripts/family_inference_audit.py --out results/family_inference_audit.json

``scripts/summaries.py`` already generates the manuscript's family-level
macros, so a second script that calls it would check nothing. This one reads
``results/`` directly, aggregates with its own code, and compares the result
against the *rendered macros* in ``report/generated/macros.tex`` -- against the
strings the manuscript actually compiles, rather than against the dictionary
that produced them.

Three things are checked, because three different mistakes are possible.

**The unit.** Each cell of the window grid holds 128 campaigns (4 held-out
targets x 32 repeats). Those campaigns share a library, a history draw and an
initial design, so they are not 128 independent observations of "does coupling
help on a new protein family". Every cross-family claim is therefore stated
over the families the artefacts hold, and the per-budget cells are reported
only as a secondary figure. The audit prints the unit and the n beside every
quantity, and fails if one family-level macro spans fewer families than
another -- the family count is read off the artefacts, never assumed, so
adding a family moves every n together instead of tripping the check.

**The interval and the test.** Recomputed here from the family-level vector:
Student-t 95% interval on n-1 degrees of freedom, and a two-sided Wilcoxon
signed-rank test, exact whenever there are no zeros and no ties. The smallest
attainable two-sided p is 2/2**n, reached exactly when every family agrees in
sign: 0.03125 at six families and 0.015625 at seven. At the floor that value
carries no more information than the sign count beside it, so the floor is
computed from n and printed with every p.

**The pairing.** Each family-level difference pairs a cell against the same
cell under another condition. ``summaries.py`` builds those vectors by
globbing two directories and subtracting elementwise, which is correct only
while the two globs enumerate the same (family, budget) sequence. Here the
pairing is by key, and any disagreement with positional pairing is reported.

The permutation experiment (``sdrefu_*``) has no generator in the package yet,
so its family-level table is computed here too, under the same rules:

    G(arm) = [recall(arm) - recall(stl)] measured
           - [recall(arm) - recall(stl)] null

for both nulls, as the quantity that says whether the uniform-history gain is
carried by the auxiliary activity values or by the act of selecting on them.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp, wilcoxon

#: Beyond this many decimals a value is not a floor or a multiple of one, and
#: printing its full binary expansion would be noise rather than precision.
#: A floor of 2/2**n has n-1 decimals, so this covers every unit in the study
#: and stops well short of the fifty-odd digits a non-dyadic double carries.
EXACT_MAX_DECIMALS = 20


def exact(p: float) -> str:
    """A probability at full precision, trailing zeros removed.

    A p that equals its floor is only visible as equal if both are set to the
    same precision. Rounded to three decimals the exact two-sided floor at
    seven families reads 0.016 beside a floor of 0.015625, and a reader
    concludes the result is near the floor rather than on it, which inverts
    what the number means: a p on its floor is the smallest value the test can
    return, so it reports unanimity and says nothing about effect size.

    The convention is shared with scripts/revision_controls_tables.py,
    scripts/history_design_contrasts.py, scripts/decompose_design.py and
    scripts/decompose_gain.py. It goes through Decimal rather than a fixed
    format width because a width has to be chosen for the deepest floor in the
    study and silently truncates anything deeper: ``.10f`` renders the cell
    level floor 2/2**14 as 0.0001220703 and drops the trailing 125.
    """
    text = format(Decimal(p).normalize(), "f")
    frac = text.split(".")[1] if "." in text else ""
    return text if len(frac) <= EXACT_MAX_DECIMALS else f"{p:.3f}"


#: The rows of the null-comparison table, in the order it prints them. One
#: list rather than two, because the supplement's sentence about which rows
#: sit on the floor is gated by counts computed over exactly these rows, and a
#: second copy would let the table and the gate drift apart while both looked
#: right. There are more family-level records than this on the artefacts; the
#: table shows this selection of them.
PERMUTATION_ROWS = ("MtUniform", "MtUnderShuf", "MtGvalueShuf", "MtUnderQ0",
                    "MtGvalueQ0", "MtNullDifference", "PooledUniform",
                    "PooledUnderShuf", "PooledGvalueShuf", "PooledUnderQ0",
                    "PooledGvalueQ0", "PooledNullDifference")


def render_p(p: float, floor: float | None) -> str:
    """Three decimals, unless p sits on the floor it could equal.

    Both sides of the comparison go through ``exact``. An earlier version of
    this file rounded the p-values and the floor alike, so the twelve rows and
    the floor beneath them all read 0.016 and agreed with each other; the file
    was self-consistent and the rounding was invisible from inside it. That is
    the third shape this defect takes, after a rounded p beside an exact floor
    and an exact p beside a rounded floor, and it is the one no check that
    compares the two rendered strings can find.
    """
    if floor is not None and p <= floor * (1.0 + 1e-9):
        return exact(p)
    return f"{p:.3f}"

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GEN = ROOT / "report" / "generated"
MACROS = GEN / "macros.tex"
#: The confirmatory contrasts and the decomposition render through their own
#: macro files, written by their own generators. A generator cannot audit
#: itself, so those files are read here and compared against the artefacts.
MACROS_CROSSED = GEN / "macros_crossed.tex"
MACROS_GAIN = GEN / "macros_gaindecomp.tex"
MACROS_SYNTH = GEN / "macros_synthetic.tex"
SYNTH = RESULTS / "synthetic_separation.json"
CROSSED = RESULTS / "crossed_auxiliary_v1" / "full" / "summary.json"
GAIN = RESULTS / "gain_decomposition.json"

#: The confirmatory pair, and the identities each rests on. An identity is
#: checked family by family, never on the aggregate: two vectors can average to
#: the same number while the pairing behind them is wrong, and wrong pairing is
#: exactly what a crossed control exists to rule out.
CONFIRMATORY = ("primary", "interaction")
CROSSED_IDENTITIES = (
    ("primary = (MM-stl) - (PP-stl)",
     "primary", "measured_gain", "permuted_gain"),
    ("interaction = (MM-MP) - (PM-PP)",
     "interaction", "response_measured_fit", "response_permuted_fit"),
    ("interaction = (MM-PM) - (MP-PP)",
     "interaction", "fit_measured_response", "fit_permuted_response"),
)
#: Where the decomposition artefact names the rungs of a ladder and the whole
#: they sum to. The rung *names* are not written here: they changed from a
#: three-way split to a two-way one midway through this work, and a hard-coded
#: list skipped the additivity check in silence rather than failing, which is
#: the defect this file exists to catch rather than commit.
GAIN_LADDERS = ("primary_ladder",)
#: Keys in a ladder that describe it rather than name a rung.
LADDER_PROSE = ("note", "caveat", "source")
#: Floating point, not a tolerance for disagreement: these are exact identities.
EXACT = 1e-9

# condition -> how to find that condition's artefact for a (family, budget).
SOURCES = {
    "withheld": "win32_{family}_b{budget}.json",
    "uniform": "winleak_{family}_b{budget}.json",
    "uniform_q0": "sdrefu_{family}_b{budget}_q0.json",
    "uniform_shuf": "sdrefu_{family}_b{budget}_shuf.json",
}


# ---------------------------------------------------------------------------
# artefacts

def cell_key(path: Path) -> tuple[str, int]:
    m = re.search(r"_(?P<family>[a-z0-9]+)_b(?P<budget>\d+)", path.name)
    return m["family"], int(m["budget"])


def load_condition(pattern: str) -> dict[tuple[str, int], dict]:
    out = {}
    for path in sorted(RESULTS.glob(pattern.format(family="*", budget="*"))):
        out[cell_key(path)] = json.loads(path.read_text(encoding="utf-8"))
    return out


def contrast(art: dict, arm: str, baseline: str = "stl") -> np.ndarray | None:
    """Per-campaign recall difference, in points. 128 values per cell."""
    arms = art.get("arms") or {}
    if arm not in arms or baseline not in arms:
        return None
    a, b = arms[arm].get("recall"), arms[baseline].get("recall")
    if a is None or b is None:
        return None
    return (np.asarray(a, float) - np.asarray(b, float)) * 100.0


def cell_means(cond: dict[tuple[str, int], dict], arm: str) -> dict:
    out = {}
    for key, art in cond.items():
        v = contrast(art, arm)
        if v is not None:
            out[key] = float(v.mean())
    return out


def to_families(cells: dict) -> dict[str, float]:
    """Budget cells -> one value per family. Two budgets on one family are not
    independent, so they are averaged rather than counted twice."""
    agg = defaultdict(list)
    for (family, _budget), v in cells.items():
        agg[family].append(v)
    return {f: float(np.mean(v)) for f, v in sorted(agg.items())}


# ---------------------------------------------------------------------------
# statistics

def summarize(values, *, unit: str, name: str, source: str, note: str = "") -> dict:
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    mean = float(x.mean())
    sem = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    half = float(student_t.ppf(0.975, n - 1) * sem) if n > 1 else 0.0
    zeros = int((x == 0).sum())
    nz = np.abs(x[x != 0])
    ties = int(len(nz) - len(np.unique(nz)))
    # With a tie or a zero the exact distribution no longer applies, and the
    # three conventions on offer disagree in the third decimal. Which one was
    # used stops being a detail the moment a p lands next to 0.05, so all of
    # them are recorded and the headline p names its rule.
    alternatives = {}
    if not np.any(x != 0):
        p, method = 1.0, "degenerate (all differences zero)"
    else:
        for label, kw in (("exact", dict(method="exact")),
                          ("approx", dict(method="approx", correction=False)),
                          ("approx_cc", dict(method="approx", correction=True)),
                          ("scipy_auto", dict())):
            try:
                alternatives[label] = float(wilcoxon(x, **kw).pvalue)
            except Exception as exc:  # scipy refuses exact for some inputs
                alternatives[label] = None
                alternatives[f"{label}_error"] = str(exc)
        if zeros == 0 and ties == 0 and n <= 50:
            p, method = alternatives["exact"], "exact"
        else:
            p = alternatives["approx_cc"]
            method = (f"normal approximation with continuity correction "
                      f"({zeros} zeros, {ties} ties make the exact "
                      "distribution inapplicable)")
    return {
        "name": name, "unit": unit, "n": n, "estimate": mean, "sem": sem,
        "ci95": [mean - half, mean + half],
        "positive": int((x > 0).sum()),
        # The rank test is the headline because the family-level vectors are a
        # handful of points and nothing vouches for their normality. The paired
        # t is reported beside it because the interval above *is* the t
        # interval, and because a rank test on n points cannot go below 2/2**n
        # however large the effect -- 0.031 at six families, 0.016 at seven.
        "p": p, "p_method": method, "p_alternatives": alternatives,
        "p_ttest": (float(ttest_1samp(x, 0.0).pvalue) if n > 1 else None),
        "zeros": zeros, "ties": ties,
        "p_floor": min(1.0, 2.0 ** (1 - n)),
        "values": [float(v) for v in x],
        "source": source, "note": note,
    }


# ---------------------------------------------------------------------------
# rendering the permutation result the manuscript had no generator for

FAMILY_LABEL = {"cyp": "CYP", "dpp": "DPP", "hdac": "HDAC",
                "jak": "JAK", "mmp": "MMP", "pi3k": "PI3K"}
"""Display names. Only a lookup for presentation, never the list of families.

Which families exist is a property of the artefacts on disk, and the tables
below read it from the records. Deriving the row list from this dict instead
would pair one family's label with another family's number as soon as the two
disagree, and it would do so silently, because every row still renders.
"""


def family_label(family: str) -> str:
    """Display name for a family, upper-cased when this dict has no entry."""
    return FAMILY_LABEL.get(family, family.upper())


def design_cells(conds: dict) -> list:
    """Every (family, budget) cell of the C4 grid, from the artefacts.

    This is the only place the cells are turned into a row for the manuscript.
    It is not the only place they are computed: ``design_table_check`` works
    out the same contrasts and the same coverage from the artefacts again, and
    compares its answer with what the rendered table says.

    DO NOT merge the two. The duplicated column order below and the identical
    list in ``design_table_check`` look like something to factor out, and
    factoring them out would empty the check. Once the grid is generated
    rather than typed, agreement between a generated table and a check that
    shared its code would be a tautology; agreement between a generated table
    and a separately written second computation is still evidence. The
    duplication is the check.
    """
    order = [("mt", "withheld"), ("mt", "uniform"),
             ("pooled", "withheld"), ("pooled", "uniform")]
    cells = []
    for family, budget in sorted(conds["uniform"]):
        art = conds["uniform"].get((family, budget))
        values = []
        for arm, cond in order:
            source = conds[cond].get((family, budget))
            if source is None:
                values = None
                break
            values.append(float(contrast(source, arm).mean()))
        if values is None or art is None:
            continue
        n_t = len(art.get("per_target")
                  or (art.get("provenance") or {}).get("targets") or [])
        coverage = art["history"] * (n_t - 1) / art["n_pool"]
        cells.append({"family": family, "budget": budget,
                      "coverage": coverage, "values": values})
    return cells


def emit_design_cells(conds: dict, tex_dir: Path) -> list:
    """The per-cell grid as a ``tabular`` body, for the supplement to input.

    A body only: the supplement keeps its own float, caption and label, as it
    does for every other generated table here.

    This grid carried a ``% summaries-exempt`` marker, because generating it
    from ``summaries.py`` would have duplicated the null-control table on the
    two rows they share. That reasoning is still correct *about
    ``summaries.py``*, which knows budgets only as ranges and knows just those
    two cells individually. It says nothing about this script, which had no
    table-emitting role when the exemption was written and which already
    recomputes all seventy values to check them. An exemption that was true
    when written and now reasons about the wrong script is worth retiring
    rather than inheriting.
    """
    cells = design_cells(conds)
    if not cells:
        return []
    rows = ["% Generated by scripts/family_inference_audit.py; do not edit.",
            "% C4 per-cell grid. Every value is recomputed from the stored",
            "% campaigns by design_table_check in the same script.",
            "\\begin{tabular}{llrrrr}", "\\toprule",
            " & & \\multicolumn{2}{c}{\\mt{} $-$ \\stl{}}"
            " & \\multicolumn{2}{c}{\\pooled{} $-$ \\stl{}} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
            "Cell & Coverage & withheld & uniform & withheld & uniform \\\\",
            "\\midrule"]
    for c in cells:
        values = " & ".join(f"${v:+.2f}$" for v in c["values"])
        rows.append(f"{family_label(c['family'])} $b{c['budget']}$ & "
                    f"${c['coverage'] * 100:.0f}\\%$ & {values} \\\\")
    # The trailing ``%`` is load-bearing, not decoration. TeX turns the final
    # end-of-line of an \input file into a space token, and the line holding
    # the \input contributes a second one. A paragraph drops only its last
    # glue item, so one space survives inside the centred line and shifts the
    # table 1.535pt left of where the typed rows put it. Commenting the
    # newline out makes the rendered page identical to the typed grid, which
    # is the condition this replacement had to meet.
    #
    # The other generated tables here end without a ``%``, and that is not an
    # inconsistency to tidy up. The rule both follow is preserve the current
    # rendering. This table is replacing rows already set in the supplement,
    # so matching them requires the ``%``; the others have been input, and
    # shipped, with that extra space since they were first written, so adding
    # a ``%`` to them would move the typeset page rather than preserve it.
    # Same rule, opposite action, because they start from different places.
    rows += ["\\bottomrule", "\\end{tabular}%", ""]
    tex_dir.mkdir(parents=True, exist_ok=True)
    out = tex_dir / "table_design_cells.tex"
    out.write_text("\n".join(rows), encoding="utf-8")
    return [out]


def emit_design_family(records: list[dict], conds: dict, tex_dir: Path) -> list[Path]:
    """The C4 history-design comparison at the family level, for the main text.

    The manuscript's own inference unit is the family: the two budget cells of
    a family share one historical draw, which the run digests demonstrate. The
    main text therefore carries one row per family, and the per-budget cell
    grid moves to the supplement, where `design_table_check` still verifies
    every typed value against the artefacts.

    `Cells >0` is retained because it is the per-cell consistency count the
    text refers to, and it is computed here rather than typed.
    """
    by_name = {r["name"]: r for r in records}
    cols = ["MtWithheld", "MtUniform", "PooledWithheld", "PooledUniform"]
    if any(c not in by_name for c in cols):
        return []
    # Read the families from the records, not from FAMILY_LABEL, and fetch each
    # cell by name below. These records carry a family -> value mapping, so
    # nothing here needs to assume two separately sorted lists agree.
    fams = sorted(by_name[cols[0]]["families"])

    # Coverage is a family property: the history is 50 per auxiliary target on
    # three auxiliaries, against the family's pool, and both budgets share it.
    coverage = {}
    for (fam, _budget), art in conds["uniform"].items():
        coverage[fam] = 3 * art["history"] / art["n_pool"]

    rows = ["\\begin{tabular}{lrrrrr}", "\\toprule",
            " & & \\multicolumn{2}{c}{\\mt{} $-$ \\stl{}}"
            " & \\multicolumn{2}{c}{\\pooled{} $-$ \\stl{}} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
            "Family & Coverage & withheld & uniform & withheld & uniform \\\\",
            "\\midrule"]
    for fam in fams:
        cells = " & ".join(f"${by_name[c]['families'][fam]:+.2f}$" for c in cols)
        rows.append(f"{family_label(fam)} & ${coverage[fam] * 100:.0f}\\%$ "
                    f"& {cells} \\\\")
    rows.append("\\midrule")
    rows.append("Mean over families & & "
                + " & ".join(f"${by_name[c]['estimate']:+.2f}$" for c in cols)
                + " \\\\")
    rows.append("Families $>0$ & & "
                + " & ".join(f"{by_name[c]['positive']}/{by_name[c]['n']}"
                             for c in cols) + " \\\\")
    # The per-cell counts, from the cells themselves rather than from a tally
    # typed beside a table that no longer lists them.
    per_cell = []
    for arm, cond in (("mt", "withheld"), ("mt", "uniform"),
                      ("pooled", "withheld"), ("pooled", "uniform")):
        vals = cell_means(conds[cond], arm)
        per_cell.append(f"{sum(1 for v in vals.values() if v > 0)}/{len(vals)}")
    rows.append("Cells $>0$ & & " + " & ".join(per_cell) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    path = tex_dir / "table_design_family.tex"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return [path]


def emit_permutation(records: list[dict], tex_dir: Path) -> list[Path]:
    """The family-level null comparison, as a supplement table and macros.

    This result was computed in a session note and typed into the manuscript by
    hand, which is the one place in the evidence package where a number had no
    generator behind it. Every value below comes from the same `summarize`
    record that the audit checks, including the per-family column, which is the
    `values` array those records already carry.

    Both nulls are rendered. The permutation null preserves each auxiliary
    target's marginal distribution and destroys only the activity--compound
    correspondence; the Gaussian null destroys the marginal too. Reporting the
    difference between them is what distinguishes "the correspondence mattered"
    from "the shape of the auxiliary column mattered".
    """
    by_name = {r["name"]: r for r in records}
    needed = ["MtUniform", "MtUnderShuf", "MtGvalueShuf",
              "PooledUniform", "PooledUnderShuf", "PooledGvalueShuf"]
    if any(n not in by_name for n in needed):
        return []
    fams = sorted(by_name[needed[0]]["families"])

    rows = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
            " & \\multicolumn{3}{c}{\\mt{} $-$ \\stl{}}"
            " & \\multicolumn{3}{c}{\\pooled{} $-$ \\stl{}} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
            "Family & measured & permuted & difference"
            " & measured & permuted & difference \\\\", "\\midrule"]
    for fam in fams:
        cells = [f"${by_name[n]['families'][fam]:+.2f}$" for n in needed]
        rows.append(f"{family_label(fam)} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
    mean = [f"${by_name[n]['estimate']:+.2f}$" for n in needed]
    rows.append("Mean & " + " & ".join(mean) + " \\\\")
    sign = [f"{by_name[n]['positive']}/{by_name[n]['n']}" for n in needed]
    rows.append("Families $>0$ & " + " & ".join(sign) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    table = tex_dir / "table_permutation.tex"
    table.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # The count is read off the records, never typed. "Six-family" survived the
    # seventh family and shipped a wrong word above a column of right numbers:
    # a comment is the one thing no value check will ever catch.
    lines = ["% Generated by scripts/family_inference_audit.py -- do not edit.",
             f"% Null comparison over {len(fams)} protein families, under "
             "uniformly sampled histories.",
             ""]
    for name in PERMUTATION_ROWS:
        r = by_name.get(name)
        if r is None:
            continue
        lo, hi = r["ci95"]
        # A LaTeX control sequence is letters only, so the `Q0` in the
        # Gaussian-null record names has to be spelled out. Without this the
        # file loads and the document then fails at \begin{document} with an
        # error that points at the macro, not at the digit.
        name = name.replace("0", "Zero")
        for pre, val in (("perm", f"${r['estimate']:+.2f}$"),
                         ("permSem", f"${r['sem']:.2f}$"),
                         ("permCi", f"$[{lo:+.2f},{hi:+.2f}]$"),
                         ("permPos", f"{r['positive']}/{r['n']}"),
                         ("permP", f"${render_p(r['p'], r['p_floor'])}$"),
                         ("permPt", f"${r['p_ttest']:.3f}$")):
            lines.append(f"\\newcommand{{\\{pre}{name}}}{{{val}}}")
        lines.append("")
    # The floor is a property of n, not of any one record, and it is the
    # sentence a reader needs next to every 0.03125 in the table. It renders
    # through exact() for the same reason the p-values above it do: a floor
    # rounded to three decimals agrees with p-values rounded the same way, and
    # the pair then looks right from inside this file while a reader comparing
    # either against the arithmetic finds a gap that is not there.
    floor = min((r["p_floor"] for r in records
                 if r["unit"] == "protein family"), default=None)
    if floor is not None:
        lines.append(f"\\newcommand{{\\permPFloor}}{{${exact(floor)}$}}")
    # The supplement says this table's rows sit on the floor where the
    # families all point one way and above it where they do not. That is a
    # universal over the rows, and an unguarded universal about floors is
    # exactly what had to be retracted from this paper once already, so the
    # counts go out as macros and the suite holds the sentence to them.
    #
    # Unanimity here is agreement in sign, not a count of positives. Two rows
    # are 0/7 and on the floor, so a gate written as positive == n would pass
    # while checking a narrower claim than the prose makes, and the prose
    # would be the only place the wider claim lived.
    family_rows = [by_name[n] for n in PERMUTATION_ROWS if n in by_name]
    on_floor = [r for r in family_rows
                if r["p"] <= r["p_floor"] * (1.0 + 1e-9)]
    unanimous = [r for r in family_rows if r["positive"] in (0, r["n"])]
    split = [r for r in family_rows if r["positive"] not in (0, r["n"])]
    for macro_name, count in (
            ("permUnanimousRows", len(unanimous)),
            ("permUnanimousAtFloor", len([r for r in unanimous
                                          if r in on_floor])),
            ("permSplitRows", len(split)),
            ("permSplitAboveFloor", len([r for r in split
                                         if r not in on_floor]))):
        lines.append(f"\\newcommand{{\\{macro_name}}}{{{count}}}")
    macros = tex_dir / "macros_permutation.tex"
    macros.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [table, macros]


# ---------------------------------------------------------------------------
# the manuscript's rendered macros

def read_macros(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*?)\}\s*$", text,
                           re.MULTILINE))


def as_number(raw: str) -> float | None:
    m = re.search(r"[-+]?\d+\.?\d*", raw.replace("$", "").replace("\\", ""))
    return float(m.group()) if m else None


def as_interval(raw: str) -> list[float] | None:
    nums = re.findall(r"[-+]?\d+\.?\d*", raw.replace("$", ""))
    return [float(nums[0]), float(nums[1])] if len(nums) >= 2 else None


def check_macro(rec: dict, base: str, macros: dict, problems: list) -> dict:
    """Compare one summary against the four macros the manuscript renders."""
    checks = {}
    want = {
        f"val{base}": (rec["estimate"], as_number),
        f"sem{base}": (rec["sem"], as_number),
        f"n{base}": (rec["n"], as_number),
        f"p{base}": (rec["p"], as_number),
    }
    for macro, (value, parse) in want.items():
        if macro not in macros:
            continue
        got = parse(macros[macro])
        places = 0 if macro.startswith("n") else (3 if macro.startswith("p") else 2)
        ok = got is not None and abs(got - round(value, places)) < 10 ** -places / 2
        checks[macro] = {"rendered": macros[macro], "recomputed": round(value, places),
                         "match": bool(ok)}
        if not ok:
            why = ""
            if macro.startswith("p") and (rec["ties"] or rec["zeros"]):
                spread = [v for k, v in rec["p_alternatives"].items()
                          if isinstance(v, float)]
                why = (f" -- {rec['ties']} ties and {rec['zeros']} zeros make "
                       "the exact test inapplicable, and the conventions span "
                       f"{min(spread):.3f}-{max(spread):.3f}; the rendered "
                       "value is scipy's default, this audit reports the "
                       "continuity-corrected one")
            problems.append(f"{macro}: manuscript says {macros[macro]}, "
                            f"artefacts give {value:.{places}f}{why}")
    if f"ci{base}" in macros:
        got = as_interval(macros[f"ci{base}"])
        want_ci = [round(v, 2) for v in rec["ci95"]]
        ok = got is not None and all(abs(a - b) < 0.005 for a, b in zip(got, want_ci))
        checks[f"ci{base}"] = {"rendered": macros[f"ci{base}"],
                               "recomputed": want_ci, "match": bool(ok)}
        if not ok:
            problems.append(f"ci{base}: manuscript says {macros[f'ci{base}']}, "
                            f"artefacts give [{want_ci[0]:+.2f},{want_ci[1]:+.2f}]")
    if f"pos{base}" in macros:
        rendered = macros[f"pos{base}"]
        want_pos = f"{rec['positive']}/{rec['n']}"
        ok = rendered.strip() == want_pos
        checks[f"pos{base}"] = {"rendered": rendered, "recomputed": want_pos,
                                "match": bool(ok)}
        if not ok:
            problems.append(f"pos{base}: manuscript says {rendered}, "
                            f"artefacts give {want_pos}")
    return checks


# ---------------------------------------------------------------------------
# the audit

def pairing_report(conds: dict) -> dict:
    """Do all four conditions cover the same cells, with the same geometry?"""
    keys = {name: set(c) for name, c in conds.items()}
    common = set.intersection(*keys.values())
    rec = {"cells": sorted(f"{f}_b{b}" for f, b in common), "problems": []}
    for name, k in keys.items():
        missing = common ^ k
        if missing:
            rec["problems"].append(
                f"{name} covers {sorted(f'{f}_b{b}' for f in [m[0] for m in missing] for b in [m[1] for m in missing])[:4]} "
                "differently from the others")
    # Same geometry per cell: a paired difference between cells of different
    # size or different repeat counts is not a paired difference.
    for key in sorted(common):
        shapes = {}
        for name, cond in conds.items():
            art = cond[key]
            n_campaigns = len(art["arms"]["stl"]["recall"])
            shapes[name] = (art["budget"], art["k"], art["history"],
                            art["repeats"], art["n_pool"], n_campaigns)
        if len({v for v in shapes.values()}) != 1:
            rec["problems"].append(f"{key[0]}_b{key[1]}: geometry differs "
                                   f"across conditions: {shapes}")
    # The uniform/withheld pair must differ in the history design and in
    # nothing else; the two nulls must share the uniform design.
    for key in sorted(common):
        if conds["withheld"][key]["history_excludes_top"] is not True:
            rec["problems"].append(f"{key[0]}_b{key[1]}: withheld artefact does "
                                   "not carry history_excludes_top")
        for name in ("uniform", "uniform_q0", "uniform_shuf"):
            if conds[name][key]["history_excludes_top"] is not False:
                rec["problems"].append(f"{key[0]}_b{key[1]}: {name} artefact "
                                       "carries history_excludes_top")
    rec["clean"] = not rec["problems"]
    return rec


def design_table_check(tex: Path, conds: dict, problems: list) -> dict:
    """Every cell of the C4 grid as the manuscript renders it, re-derived.

    The family means underneath that grid are the paper's cross-family
    evidence, so an error in a row would be an error in the evidence, and for
    a long time nothing checked it: a ``% summaries-exempt`` marker excused it
    from generation, which was read as excusing it from being right.

    What this validates changes with where the grid lives, and it is worth
    being exact about it. While the rows are typed into the supplement, this
    catches a transcription error. Once they come from
    ``emit_design_cells`` there is no transcription left to catch, and what
    remains is staleness, a parsing or formatting fault, and a column order
    changed in one place and not the other. That last one is only catchable
    while the four arm/condition pairs below are written out here
    independently of the identical list in ``design_cells``.

    DO NOT merge the two lists, or the coverage formula below with the one in
    ``design_cells``. They are duplicated on purpose. Sharing them would turn
    this from a second computation into a restatement of the first, and the
    check would pass for every grid the emitter could possibly produce,
    including a wrong one.
    """
    rec = {"rows": 0, "cells": 0, "problems": [], "found_in": None}
    marker = "Cell & Coverage & withheld & uniform"
    # The family-level summary is in the main text and the per-budget cell grid
    # in the supplement, so both are searched. A marker found in neither is a
    # problem, not a silent skip: the previous version returned quietly, which
    # would have retired this check the moment the table moved.
    paths = [tex] if isinstance(tex, Path) else list(tex)
    hit = next((q for q in paths if q.exists()
                and marker in q.read_text(encoding="utf-8")), None)
    if hit is None:
        # The count is read off the table, never typed. "48" was right at six
        # families and survived into seven, where the grid carries 56: a
        # literal in a message is as stale-prone as one in the prose.
        problems.append("the C4 per-cell grid was not found in "
                        + ", ".join(q.name for q in paths)
                        + "; its typed values are no longer checked")
        return rec
    rec["found_in"] = hit.name
    text = hit.read_text(encoding="utf-8")
    body = text.split(marker)[1].split("\\midrule")[1]
    order = [("mt", "withheld"), ("mt", "uniform"),
             ("pooled", "withheld"), ("pooled", "uniform")]
    for line in body.splitlines():
        cols = [c.strip() for c in line.split("&")]
        if len(cols) != 6 or not re.match(r"^[A-Z0-9]+ \$b\d+\$$", cols[0]):
            continue
        rec["rows"] += 1
        family = cols[0].split()[0].lower()
        budget = int(re.search(r"\d+", cols[0].split()[1]).group())
        coverage = int(re.search(r"\d+", cols[1]).group())
        typed = [float(re.search(r"[-+][\d.]+", c).group()) for c in cols[2:]]
        for (arm, cond), value in zip(order, typed):
            art = conds[cond].get((family, budget))
            if art is None:
                rec["problems"].append(f"{family} b{budget}: no {cond} artefact")
                continue
            got = float(contrast(art, arm).mean())
            rec["cells"] += 1
            if round(got, 2) != round(value, 2):
                rec["problems"].append(
                    f"{family} b{budget} {arm}/{cond}: table {value:+.2f}, "
                    f"artefacts {got:+.2f}")
        art = conds["uniform"].get((family, budget))
        if art is not None:
            n_t = len(art.get("per_target")
                      or (art.get("provenance") or {}).get("targets") or [])
            got = art["history"] * (n_t - 1) / art["n_pool"]
            if abs(round(got * 100) - coverage) > 1:
                rec["problems"].append(
                    f"{family} b{budget}: coverage {coverage}% typed, "
                    f"{got:.1%} in the artefact")
    problems += rec["problems"]
    return rec


def positional_pairing_check(a: dict, b: dict) -> dict:
    """Does subtracting two sorted globs elementwise agree with pairing by key?

    `summaries.py` builds its cell-level vectors that way. It is correct here,
    and silently wrong the moment one condition gains or loses a cell.
    """
    ka, kb = sorted(a), sorted(b)
    by_key = np.array([a[k] - b[k] for k in ka if k in b])
    positional = np.array([a[x] - b[y] for x, y in zip(ka, kb)])
    agree = (len(ka) == len(kb) and ka == kb
             and np.allclose(by_key, positional))
    return {"aligned": bool(agree), "n_by_key": int(len(by_key)),
            "n_positional": int(len(positional))}


def camel(name: str) -> str:
    """``response_measured_fit`` -> ``ResponseMeasuredFit``, as the generators
    spell it when they build a macro name out of a component key."""
    return "".join(w.capitalize() for w in name.split("_"))


def compare(macro: str, rendered: str | None, value, places: int,
            checks: dict, problems: list) -> None:
    """One rendered macro against one recomputed number.

    A macro the manuscript does not define is a problem, not a skip: the
    quantities checked here carry the paper's confirmatory claims, and silently
    passing over a missing one is how an emptied macro file goes unnoticed.
    """
    if rendered is None:
        checks[macro] = {"rendered": None, "recomputed": round(value, places),
                         "match": False}
        problems.append(f"{macro}: not defined in the generated macros, "
                        f"artefacts give {value:.{places}f}")
        return
    got = as_number(rendered)
    ok = got is not None and abs(got - round(value, places)) < 10 ** -places / 2
    checks[macro] = {"rendered": rendered, "recomputed": round(value, places),
                     "match": bool(ok)}
    if not ok:
        problems.append(f"{macro}: manuscript says {rendered}, artefacts give "
                        f"{value:.{places}f}")


def compare_interval(macro: str, rendered: str | None, ci, checks: dict,
                     problems: list) -> None:
    want = [round(v, 2) for v in ci]
    if rendered is None:
        checks[macro] = {"rendered": None, "recomputed": want, "match": False}
        problems.append(f"{macro}: not defined in the generated macros")
        return
    got = as_interval(rendered)
    ok = got is not None and all(abs(a - b) < 0.005 for a, b in zip(got, want))
    checks[macro] = {"rendered": rendered, "recomputed": want, "match": bool(ok)}
    if not ok:
        problems.append(f"{macro}: manuscript says {rendered}, artefacts give "
                        f"[{want[0]:+.2f},{want[1]:+.2f}]")


def crossed_check(macros: dict, problems: list) -> dict:
    """C1, C2 and the crossed cell means, recomputed from the checkpoints.

    ``summarize_crossed_auxiliary.py`` writes ``macros_crossed.tex``; this
    reads the per-family vectors it stored and re-derives every estimate with
    the audit's own statistic, so the macros are checked against the artefacts
    rather than against the dictionary that rendered them.
    """
    if not CROSSED.exists():
        return {}
    art = json.loads(CROSSED.read_text(encoding="utf-8"))
    est = art["estimates"]
    # Names only: the artefact's "families" maps each name to its whole record,
    # and keeping that here would copy the entire campaign into the audit JSON.
    fams = list(art["families"])
    out: dict = {"families": fams, "n": len(fams), "contrasts": {},
                 "identities": {}, "checks": {}}

    for name, rec in est.items():
        got = summarize(rec["values"], unit="protein family",
                        name=camel(name), source=str(CROSSED.name),
                        note="crossed auxiliary control")
        out["contrasts"][name] = got
        base = "cross" + camel(name)
        compare(base, macros.get(base), got["estimate"], 2,
                out["checks"], problems)
        compare_interval(base + "Ci", macros.get(base + "Ci"), got["ci95"],
                         out["checks"], problems)
        compare(base + "Positive", macros.get(base + "Positive"),
                got["positive"], 0, out["checks"], problems)
        # Only the confirmatory contrasts carry a rendered p, by design.
        if base + "P" in macros:
            compare(base + "P", macros[base + "P"], got["p"], 6,
                    out["checks"], problems)

    for label, lhs, a, b in CROSSED_IDENTITIES:
        if not all(k in est for k in (lhs, a, b)):
            continue
        resid = float(np.abs(np.asarray(est[lhs]["values"], float)
                             - (np.asarray(est[a]["values"], float)
                                - np.asarray(est[b]["values"], float))).max())
        out["identities"][label] = resid
        if resid > EXACT:
            problems.append(f"crossed identity broken, {label}: families "
                            f"disagree by up to {resid:.3g} points")

    compare("crossFamilies", macros.get("crossFamilies"), len(fams), 0,
            out["checks"], problems)
    return out


def gain_check(macros: dict, problems: list) -> dict:
    """The three rungs of the decomposition, and that they sum to the total.

    ``decompose_gain.py`` asserts additivity when it builds the artefact. That
    protects the artefact, not the manuscript: the rendered macros can still go
    stale against it, and nothing was reading them.
    """
    if not GAIN.exists():
        return {}
    art = json.loads(GAIN.read_text(encoding="utf-8"))
    per_family = art["per_family"]
    fams = sorted(per_family)
    out: dict = {"families": fams, "n": len(fams), "components": {},
                 "identities": {}, "checks": {}}

    comps = sorted({c for rec in per_family.values()
                    for c in rec["components"]})
    for comp in comps:
        vec = [per_family[f]["components"][comp] for f in fams]
        got = summarize(vec, unit="protein family", name=camel(comp),
                        source=str(GAIN.name), note="gain decomposition rung")
        out["components"][comp] = got
        base = "gain" + camel(comp)
        compare(base, macros.get(base), got["estimate"], 2,
                out["checks"], problems)
        compare_interval(base + "Ci", macros.get(base + "Ci"), got["ci95"],
                         out["checks"], problems)
        compare(base + "N", macros.get(base + "N"), got["n"], 0,
                out["checks"], problems)
        rendered_pos = macros.get(base + "Positive")
        want_pos = f"{got['positive']}/{got['n']}"
        ok = rendered_pos is not None and rendered_pos.strip() == want_pos
        out["checks"][base + "Positive"] = {"rendered": rendered_pos,
                                            "recomputed": want_pos,
                                            "match": bool(ok)}
        if not ok:
            problems.append(f"{base}Positive: manuscript says {rendered_pos}, "
                            f"artefacts give {want_pos}")

    # The ladders are read from the artefact, which names its own rungs.
    ladders = []
    for key in GAIN_LADDERS:
        rungs = art.get(key) or {}
        parts = [k for k in rungs if k != "total" and k not in LADDER_PROSE]
        if parts and "total" in rungs:
            ladders.append((f"{' + '.join(parts)} = total", parts, "total"))
    if not ladders:
        problems.append("the decomposition artefact names no ladder to check; "
                        "its additivity claim cannot be verified")
    for label, parts, whole in ladders:
        absent = [p for p in (*parts, whole) if p not in comps]
        if absent:
            # Not a skip. A rung the artefact names but does not carry is how
            # the additivity check would go quiet without anyone noticing.
            problems.append(f"decomposition identity {label}: the per-family "
                            f"records carry no {', '.join(absent)}")
            continue
        resid = max(abs(sum(per_family[f]["components"][p] for p in parts)
                        - per_family[f]["components"][whole]) for f in fams)
        out["identities"][label] = resid
        if resid > EXACT:
            problems.append(f"decomposition identity broken, {label}: "
                            f"families disagree by up to {resid:.3g} points")

    compare("gainFamilies", macros.get("gainFamilies"), len(fams), 0,
            out["checks"], problems)
    return out


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm adjusted p values, preserving labels and monotonicity."""
    ordered = sorted(pvalues, key=pvalues.get)
    result, running = {}, 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * pvalues[key]))
        result[key] = running
    return result


_INPUT = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")


def prose_documents(tops, seen=None) -> list:
    """``tops`` and every ``.tex`` they pull in, depth first, each once.

    The prose checks below search the manuscript for typed numbers. The
    manuscript is not two files: ``supplement.tex`` reaches S8 only through
    ``\\input{revision_controls}``, so a check that opens the named files alone
    silently covers less than it reports. That is the same defect these checks
    exist to catch, so the document set is followed rather than listed.
    """
    seen = set() if seen is None else seen
    found = []
    for top in tops:
        tex = Path(top).resolve()
        if tex in seen or not tex.is_file():
            continue
        seen.add(tex)
        found.append(tex)
        for m in _INPUT.finditer(tex.read_text(encoding="utf-8")):
            child = tex.parent / m.group(1)
            if child.suffix != ".tex":
                child = child.with_suffix(".tex")
            found.extend(prose_documents([child], seen))
    return found


# ---------------------------------------------------------------------------
# limitation claims an artefact can falsify
#
# Every other check in this file protects a sentence that quotes a quantity.
# That is why a limitation claim slips past all of them. "Other acquisition
# rules are untested" cites no number, so no macro behind it can go stale, no
# generator touches it, and no test covers it. It survives a correct build and
# a green suite, and it stops being true the moment a file appears on disk.
#
# So the trigger is inverted here. The sentence is not falsified by a number
# moving. It is falsified by an artefact existing.
#
# DO NOT REPLACE THIS WITH A GENERAL SCAN of the prose for claim-like wording.
# It was considered and rejected. Natural-language scope and negation defeat
# it: a hand sweep of the live manuscript found that almost every "untested"
# and "unquantified" sentence was either a different sense of the word or
# still true, and no pattern separates those from the one real hit. A check
# that cries wolf on a dozen true sentences is worse than no check, because
# the next person learns to skip it. Each entry below is written by hand and
# paired with a concrete predicate, so every alarm is real by construction.
#
# WHAT THIS CANNOT DO. It catches regressions on claims someone registered.
# It cannot discover an unregistered stale claim, and it would not have found
# the acquisition one: a human read the manuscript against the results and
# noticed. That sweep does not automate, and nothing here should be read as
# covering it. A check that states its blind spot is worth more than one that
# implies coverage it does not have.
#
# To add an entry, write the sentence exactly as the manuscript sets it, then
# a predicate returning (falsified, evidence) where evidence says in words
# what was found on disk.


def _non_ei_acquisition_rules() -> tuple[bool, str]:
    """Acquisition rules other than the campaigns' expected improvement.

    The scan stores one artefact per family, budget and rule, so the rules it
    covers are read off the filenames rather than counted here.
    """
    rules = set()
    for path in RESULTS.glob("acq_*_b*_*.json"):
        match = re.fullmatch(r"acq_.+_b\d+_(.+)", path.stem)
        if match:
            rules.add(match.group(1))
    rules.discard("ei")
    if not rules:
        return False, "no non-EI acquisition artefact under results/"
    return True, (f"{len(rules)} non-EI acquisition rules scanned: "
                  + ", ".join(sorted(rules)))


#: Each entry: the sentence as the manuscript sets it, a predicate that says
#: whether an artefact has falsified it, and why that artefact contradicts it.
STALE_CLAIMS = (
    {"name": "other-acquisition-rules-untested",
     "claim": "Other acquisition rules are untested",
     "falsified_by": _non_ei_acquisition_rules,
     "why": "the acquisition scan evaluates rules beyond the expected "
            "improvement the campaigns run, so the sentence understates "
            "what the paper has tested"},
)


def stale_claim_check(papers, problems: list) -> dict:
    """Report registered claims whose falsifying artefact is now on disk.

    A claim is flagged only when both halves hold: the artefact exists and the
    sentence is still in the prose. Either alone is fine, since a claim may be
    written before its artefact or removed after one.
    """
    documents = prose_documents(papers)
    text = {path: path.read_text(encoding="utf-8") for path in documents}
    results = []
    for entry in STALE_CLAIMS:
        falsified, evidence = entry["falsified_by"]()
        sites = [p.name for p, body in text.items() if entry["claim"] in body]
        stale = bool(falsified and sites)
        results.append({"name": entry["name"], "claim": entry["claim"],
                        "artefact_present": falsified, "evidence": evidence,
                        "sites": sites, "stale": stale})
        if stale:
            problems.append(
                f"stale claim {entry['name']}: \"{entry['claim']}\" is still "
                f"in {', '.join(sites)}, but {evidence}; {entry['why']}")
    return {"documents": [p.name for p in documents], "claims": results}


#: The sentences in which Supplement S8.4 and the Discussion quote the
#: simulation. Each is anchored to its own prose, so a number can only match
#: where it is actually claimed and not somewhere else in the document.
#: a decimal that cannot swallow the full stop that ends a sentence. Written
#: ``[\d.]+`` it matched "2.792." and the check died converting it, which is
#: why the number pattern is spelled out rather than reused from a digit class.
_NUM = r"(\d+(?:\.\d+)?)"

SYNTH_PROSE = (
    ("main text pair", _NUM + r"\s+versus\s+" + _NUM + r"\s+hits per batch",
     ("measured|0.25|0", "permuted|0.25|0")),
    ("S8.4 grid", r"yielded\s+" + _NUM + r",\s*" + _NUM + r"\s+and\s+"
                  + _NUM + r"\s+hits\s+against\s+" + _NUM + r",\s*" + _NUM
                  + r"\s+and\s+" + _NUM,
     ("measured|0.25|-0.8", "measured|0.25|0", "measured|0.25|0.8",
      "permuted|0.25|-0.8", "permuted|0.25|0", "permuted|0.25|0.8")),
    ("S8.4 high-strength pair",
     r"counts were\s+" + _NUM + r"\s+and\s+" + _NUM,
     ("measured|0.75|0", "permuted|0.75|0")),
)


def synthetic_check(papers, macros: dict, problems: list,
                    resimulate: bool = True) -> dict:
    """Supplement S8.4, re-derived rather than read back.

    The simulation is deterministic and takes seconds, so this re-runs it and
    compares the rendered macros against a fresh result. Reading the stored
    artefact would check only that the macros were rendered from it, and the
    thing worth knowing is whether either still matches the simulation.

    Until the manuscript renders the macros, the literals typed into the prose
    are checked too, each anchored to the sentence that claims it.
    """
    out: dict = {"source": None, "cells": {}, "checks": {}, "typed": []}
    summary = None
    if resimulate:
        try:
            sys.path.insert(0, str(ROOT / "scripts"))
            import synthetic_separation as S
            summary = S.summarize(S.simulate())
            out["source"] = "re-simulated"
        except Exception as exc:  # the simulation must not silently vanish
            problems.append(f"cannot re-run the S8.4 simulation ({exc}); "
                            "its numbers cannot be verified")
    if summary is None and SYNTH.exists():
        summary = json.loads(SYNTH.read_text(encoding="utf-8"))
        out["source"] = out["source"] or "stored artefact"
    if summary is None:
        problems.append("no artefact and no simulation for Supplement S8.4")
        return out

    out["cells"] = summary["cells"]
    out["seeds"] = summary["seeds"]
    flat = {f"{arm}|{key}": value
            for key, arms in summary["cells"].items()
            for arm, value in arms.items()}

    import synthetic_separation as S  # names only; the values are above
    for key, arms in summary["cells"].items():
        strength, loading = (float(v) for v in key.split("|"))
        for arm, value in arms.items():
            name = S.macro_name(arm, strength, loading)
            if name:
                compare(name, macros.get(name), value, S.PLACES,
                        out["checks"], problems)
    compare("synthSeeds", macros.get("synthSeeds"), summary["seeds"], 0,
            out["checks"], problems)

    for label, pattern, keys in SYNTH_PROSE:
        for tex in papers:
            if not Path(tex).is_file():
                continue
            for m in re.finditer(pattern, Path(tex).read_text(encoding="utf-8")):
                for typed, key in zip(m.groups(), keys):
                    want = flat.get(key)
                    if want is None:
                        continue
                    places = len(typed.split(".")[1]) if "." in typed else 0
                    ok = abs(float(typed) - want) <= 0.5 * 10 ** -places + 1e-12
                    out["typed"].append({"file": Path(tex).name,
                                         "where": label, "value": typed,
                                         "expected": round(want, places),
                                         "match": ok})
                    if not ok:
                        problems.append(
                            f"{Path(tex).name} ({label}): typed {typed} for "
                            f"{key}, simulation gives {want:.{places}f}")
    return out


#: ``Supplement~S2.8`` and friends: section numbers typed into the prose as
#: plain text. They are not ``\ref`` commands, so LaTeX never resolves them and
#: ``report/build.sh``'s undefined-reference grep cannot see them. Reorder a
#: supplement section and every literal silently denotes something else.
_CITE = re.compile(r"Supplement~(S\d+(?:\.\d+)?)")

#: ``\contentsline`` as the supplement's table of contents writes it. This is
#: the built document's own numbering, which is the authority: the sources say
#: what order the sections come in, but only the build says what they are
#: numbered.
_TOC = re.compile(r"\\contentsline \{(section|subsection)\}"
                  r"\{\\numberline \{(S[\d.]+)\}(.*?)\}\{(\d+)\}")

#: the same two levels as the sources write them, and the ``\input`` commands
#: between them, matched together so that position is preserved. Scanning each
#: file to its end before descending into what it includes gives the wrong
#: order the moment a section follows an ``\input``, which is what
#: ``supplement.tex`` does: the subsection after ``\input{revision_controls}``
#: belongs *after* that file's sections, and LaTeX numbers it accordingly.
#: Starred forms are excluded because an unnumbered section takes no number
#: and must not consume one.
_SEC = re.compile(
    r"\\(?P<kind>section|subsection)(?P<star>\*?)\{(?P<title>[^}]*)\}"
    r"|\\(?P<inc>input|include)\s*\{(?P<path>[^}]+)\}")

#: a comment runs from an unescaped ``%`` to the end of the line. LaTeX never
#: sees it, so neither should this: a commented-out section would otherwise be
#: counted in the sources and not in the built document.
_COMMENT = re.compile(r"(?<!\\)%.*")

CITATIONS = RESULTS / "supplement_citations.json"


def toc_sections(toc: Path) -> list:
    """The built supplement's numbered sections, in order."""
    if not toc.is_file():
        return []
    return [(k, n, t, int(pg))
            for k, n, t, pg in _TOC.findall(toc.read_text(encoding="utf-8"))]


def source_sections(top: Path, seen: set = None) -> list:
    """The sections the sources declare, in the order LaTeX reads them."""
    seen = set() if seen is None else seen
    top = Path(top).resolve()
    if top in seen or not top.is_file():
        return []
    seen.add(top)
    text = _COMMENT.sub("", top.read_text(encoding="utf-8"))
    out = []
    for m in _SEC.finditer(text):
        if m.group("inc"):
            child = top.parent / m.group("path")
            if child.suffix != ".tex":
                child = child.with_suffix(".tex")
            out.extend(source_sections(child, seen))
        elif not m.group("star"):
            out.append((m.group("kind"), m.group("title"), top.name))
    return out


#: Files under ``report/generated/`` that no document reads, on purpose. Each
#: entry states why, because a bare list of names rots into a list of things
#: nobody dares delete. An entry whose file is read, or no longer exists, is
#: reported too: the point of the list is that it stays true.
PARKED = {
    "macros_acquisition":
        "acquisition-rule scan; generated and verified but wired into no "
        "document, while the main text still says other rules are untested. "
        "Awaiting a decision on whether it is shown.",
    "table_acquisition_scan":
        "the table for macros_acquisition; parked with it.",
    "macros_generality":
        "generality sweep over acquisition rules; same position as the "
        "acquisition scan, awaiting a decision on whether it is shown.",
    "table_generality_acquisition":
        "the table for macros_generality; parked with it.",
    "macros_synthetic":
        "Supplement S8.4. The manuscript edits that render these macros are "
        "prepared and wait on the main text being quiet; until then the "
        "prose still types the numbers and the audit checks the literals.",
    "table_design":
        "pooled history-design summary. The supplement shows the per-cell "
        "grid instead, which design_table_check verifies value by value.",
    "table_design_family":
        "per-family roll-up of that same per-cell grid: each row is the mean "
        "of the two budget cells the supplement already prints.",
    "table_gaindecomp_main":
        "compact variant of table_gaindecomp, which is read; it differs only "
        "by dropping the Adds column.",
    "table_gaindecomp_families":
        "per-family cut of the decomposition, from decompose_gain.py; that "
        "work is still moving.",
    "table_gaindecomp_provenance":
        "legacy-versus-verified provenance table, from decompose_gain.py; "
        "that work is still moving.",
    "table_transferslope_targets":
        "per-target detail behind table_transferslope, which is read.",
    "macros_covariance":
        "covariance-structure work in progress: the generator was written "
        "minutes before this entry and an agent is still on it. Not yet "
        "triaged. Note it reports six families where the revision has seven.",
    "table_covariance_structure":
        "the table for macros_covariance; parked with it, untriaged.",
}


#: Files parked only until the generality sweep finishes. Parking them is
#: right while the sweep is incomplete and wrong the moment it is not: the
#: scan answers a reviewer directly, while the main text still says the work
#: is untested. The condition is read from the sweep's own macros rather than
#: remembered by anybody.
RELEASE_WHEN_SWEEP_DONE = ("macros_acquisition", "table_acquisition_scan",
                           "macros_generality", "table_generality_acquisition")


def sweep_complete(gen: Path):
    """Has the generality sweep covered every cell it expects?

    ``macros_generality.tex`` reports an expected cell count and, per
    acquisition rule, how many of them it has. The sweep is done when every
    rule has them all. Returns None when the question cannot be answered,
    which is not the same as "no".
    """
    f = gen / "macros_generality.tex"
    if not f.is_file():
        return None
    text = f.read_text(encoding="utf-8")
    m = re.search(r"\\newcommand\{\\genAcqExpectedCells\}\{(\d+)\}", text)
    if not m:
        return None
    want = int(m.group(1))
    got = re.findall(r"\\newcommand\{\\genAcqCells[A-Za-z]*\}\{(\d+)/(\d+)\}",
                     text)
    if not got:
        return None
    return all(int(a) == int(b) == want for a, b in got), got, want


def input_graph(tops):
    """Every ``.tex`` the build reads, and every target it names.

    Targets are resolved to paths rather than compared as text. A name test
    would be wrong here in both directions: ``table_design`` is a prefix of
    ``table_design_family`` and ``macros`` is a prefix of thirteen other
    files, so a substring match reports the shorter name as used whenever
    only the longer one is read.
    """
    seen: set = set()
    targets: dict = {}
    stack = [Path(t).resolve() for t in tops]
    while stack:
        tex = stack.pop()
        if tex in seen or not tex.is_file():
            continue
        seen.add(tex)
        for m in _INPUT.finditer(tex.read_text(encoding="utf-8")):
            raw = m.group(1)
            child = tex.parent / raw
            if child.suffix != ".tex":
                child = child.with_suffix(".tex")
            child = child.resolve()
            targets.setdefault(child, []).append((tex.name, raw))
            stack.append(child)
    return seen, targets


def writes(stem: str) -> list:
    """Scripts that name this exact generated file.

    Matched with a boundary, never as a substring: ``regenerate_tables.py``
    has a *function* called ``table_design``, and ``table_design`` sits inside
    ``table_design_family``. Both would be false positives.
    """
    exact = re.compile(re.escape(stem) + r"\.tex|[\"']" + re.escape(stem)
                       + r"[\"']")
    return [py.name for py in sorted((ROOT / "scripts").glob("*.py"))
            if exact.search(py.read_text(encoding="utf-8", errors="replace"))]


#: ``scripts/regenerate_report.py``, the documented command a reviewer runs.
PIPELINE = ROOT / "scripts" / "regenerate_report.py"


def pipeline_scripts() -> set | None:
    """Script filenames the documented regeneration runs, or None.

    ``None`` means the stage list could not be read, and it is not the same
    as the empty set. Every caller treats it as "cannot tell", which counts
    as missing: a coverage check that waved files through because it failed
    to parse the pipeline would be worse than no check, since it would go
    quiet exactly when the repository shape changed.

    The list is parsed, not imported. Importing would run the module, and a
    check that has to execute the thing it audits is a check that can be
    broken by that thing.
    """
    try:
        tree = ast.parse(PIPELINE.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    for node in ast.walk(tree):
        target = None
        if isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, ast.Assign) and node.targets:
            target = node.targets[0]
        if not (isinstance(target, ast.Name) and target.id == "STAGES"):
            continue
        if node.value is None:
            return None
        names = set()
        for call in ast.walk(node.value):
            if not (isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "Stage"):
                continue
            argv = next((k.value for k in call.keywords if k.arg == "argv"),
                        None)
            if argv is None and len(call.args) >= 2:
                argv = call.args[1]
            if not isinstance(argv, (ast.Tuple, ast.List)) or not argv.elts:
                return None
            first = argv.elts[0]
            if not isinstance(first, ast.Constant) \
                    or not isinstance(first.value, str):
                return None
            names.add(Path(first.value).name)
        return names or None
    return None


def coverage_check(tops, problems: list, parked: dict = None,
                   pipeline: set | None = ...) -> dict:
    """Generated files nothing reads, and inputs nothing generates.

    A generator that runs, passes its tests and writes a file no document
    reads produces nothing a reviewer will ever see. The build stays clean,
    because a file that is never input cannot fail to typeset. Only this
    comparison notices.

    The inverse matters too: a document that inputs a file no script writes
    is depending on something that will not come back when the generated
    directory is rebuilt.
    """
    parked = PARKED if parked is None else parked
    # derived from the documents being checked, so pointing this at a copied
    # tree moves the generated directory with it instead of silently reading
    # the real one and comparing two different trees against each other.
    gen = Path(tops[0]).resolve().parent / "generated"
    if pipeline is ...:
        pipeline = pipeline_scripts()
    out = {"produced": 0, "read": [], "orphans": [], "dangling": [],
           "unwritten": [], "stale_parked": [], "pending": []}

    def pending(stem: str) -> bool:
        """Is this file missing only because its stage has not run yet?

        A reviewer regenerating from empty runs twenty stages in order, and
        at any point the later stages' outputs do not exist. Reporting those
        as missing turns a half-built tree into a failure, which is how this
        check brought the documented rebuild down two stages from the end.

        The question is answered from the stage list, never assumed. A file
        no script writes is still missing, which is the case this check
        exists for, and so is a file written only by something the pipeline
        never runs. If the stage list cannot be read, ``pipeline`` is None
        and nothing is pending.
        """
        if not pipeline:
            return False
        return bool(set(writes(stem)) & pipeline)

    _seen, targets = input_graph(tops)
    read = {t for t in targets if t.is_file()}
    produced = sorted(gen.glob("*.tex"))
    out["produced"] = len(produced)

    for f in produced:
        if f.resolve() in read:
            out["read"].append(f.stem)
            continue
        out["orphans"].append(f.stem)
        if f.stem not in parked:
            problems.append(
                f"report/generated/{f.name} is written by "
                f"{', '.join(writes(f.stem)) or 'some generator'} but no "
                "document inputs it: nothing it reports reaches a reader. "
                "Wire it in, delete it, or park it in PARKED with a reason")

    for target, named_by in sorted(targets.items()):
        if not target.is_file():
            if pending(target.stem):
                out["pending"].append(target.stem)
                continue
            for who, raw in named_by:
                problems.append(f"{who} inputs {raw}, which does not exist"
                                + ("" if pipeline else
                                   " (the stage list could not be read, so "
                                   "nothing was treated as pending)"))
                out["dangling"].append(raw)
        elif target.parent == gen.resolve() and not writes(target.stem):
            problems.append(
                f"{named_by[0][0]} inputs generated/{target.stem}, which no "
                "script writes: it will not come back if report/generated is "
                "rebuilt")
            out["unwritten"].append(target.stem)

    done = sweep_complete(gen)
    if done is not None:
        complete, ratios, want = done
        out["sweep"] = {"complete": complete, "cells": ratios,
                        "expected": want}
        still = [k for k in RELEASE_WHEN_SWEEP_DONE
                 if k in parked and k in out["orphans"]]
        if complete and still:
            problems.append(
                "the generality sweep has all "
                f"{want} cells, and {', '.join(still)} are still parked: "
                "parking them now hides the finding this check exists to "
                "catch, with the main text still calling the work untested")

    for stem, why in sorted(parked.items()):
        f = gen / f"{stem}.tex"
        if not f.is_file():
            # Same reason as the dangling branch. A parked file whose
            # generator is a stage that has not run yet is absent, not
            # retired, and on a tree built from empty most of them are.
            if pending(stem):
                out["pending"].append(stem)
                continue
            out["stale_parked"].append(stem)
            problems.append(f"PARKED lists {stem}, which no longer exists; "
                            "remove the entry")
        elif f.resolve() in read:
            out["stale_parked"].append(stem)
            problems.append(f"PARKED lists {stem} as deliberately unread, but "
                            "a document now inputs it; remove the entry")
    return out


def citation_check(papers, problems: list, update: bool = False,
                   toc: Path = None) -> dict:
    """Hand-typed ``Supplement~SX.Y`` numbers, against the built numbering.

    Three things are asserted, and one deliberately is not.

    The first is that the table of contents still describes the sources. It is
    a build output: edit the supplement without rebuilding and it records the
    previous numbering, so checking against it would quietly certify a stale
    answer. Comparing its section list with the sources catches exactly the
    staleness that matters -- a section added, removed or moved -- and does not
    fire when a generated macro file is rewritten, which happens constantly and
    changes no numbering.

    The second is that every typed number denotes a section that exists.

    The third is that it denotes the *same* section it denoted when the
    baseline in ``results/supplement_citations.json`` was last reviewed. That
    is what catches a reordering: the number still exists and still typesets,
    but it now names something else, and nothing else in the build says so.

    What is not asserted is whether a section title "looks related" to the
    citing sentence. That was measured before it was trusted: of 25 citations
    checked by hand and found correct, 17 share no content word with the title
    they cite, because prose cites a section for what is in it rather than by
    repeating its name. A rule flagging those would have been wrong two times
    in three, and a check that cries wolf is one nobody reads. The reviewed
    baseline does that job exactly instead of approximately.
    """
    out = {"sections": {}, "cited": {}, "baseline": None, "new": [],
           "stale": False}
    # everything is read from the directory the checked documents live in, so
    # pointing --paper at a copy moves the table of contents and the
    # supplement sources with it rather than silently reading the originals.
    base = Path(papers[0]).parent if papers else ROOT / "report"
    toc = toc or (base / "supplement.toc")
    built = toc_sections(toc)
    if not built:
        problems.append(f"no supplement table of contents at {toc.name}; the "
                        "typed Supplement~SX.Y numbers cannot be resolved")
        return out

    src = source_sections(base / "supplement.tex")
    if [(k, t) for k, t, _ in src] != [(k, t) for k, _, t, _ in built]:
        out["stale"] = True
        problems.append(
            f"{toc.name} no longer matches the supplement sources "
            f"({len(built)} sections built, {len(src)} in the sources); "
            "rebuild the supplement before trusting any typed section number")
        return out

    out["sections"] = {n: t for _, n, t, _ in built}
    pages = {n: pg for _, n, _, pg in built}

    for tex in papers:
        tex = Path(tex)
        if not tex.is_file():
            continue
        text = tex.read_text(encoding="utf-8")
        for m in _CITE.finditer(text):
            num = m.group(1)
            lo = max(text.rfind(".", 0, max(m.start() - 60, 0)) + 1, 0)
            hi = text.find(".", m.end())
            quote = " ".join(text[lo:hi if hi > 0 else None].split())[:140]
            out["cited"].setdefault(num, []).append(
                {"file": tex.name, "quote": quote})

    for num in sorted(out["cited"]):
        if num not in out["sections"]:
            where = ", ".join(sorted({c["file"] for c in out["cited"][num]}))
            problems.append(f"{where}: Supplement~{num} is typed into the "
                            f"prose but the supplement has no section {num}")

    baseline = {}
    if CITATIONS.is_file():
        baseline = json.loads(CITATIONS.read_text(encoding="utf-8"))
    reviewed = baseline.get("citations", {})
    out["baseline"] = baseline.get("source")

    if update:
        CITATIONS.parent.mkdir(parents=True, exist_ok=True)
        CITATIONS.write_text(json.dumps({
            "note": "Reviewed baseline for the hand-typed Supplement~SX.Y "
                    "numbers in the prose. These are plain text, not \\ref "
                    "commands, so LaTeX cannot check them. Each number is "
                    "recorded with the section it denoted when the pairing "
                    "was last confirmed by hand. Regenerate deliberately, "
                    "with scripts/family_inference_audit.py "
                    "--update-citations, and only after checking that every "
                    "pairing is still the intended one.",
            "source": toc.name,
            "sections": out["sections"],
            "citations": {n: {"title": out["sections"].get(n),
                              "page": pages.get(n),
                              "times": len(out["cited"][n]),
                              "quote": out["cited"][n][0]["quote"]}
                          for n in sorted(out["cited"])},
        }, indent=1) + "\n", encoding="utf-8")
        return out

    if not reviewed:
        problems.append(
            "no reviewed baseline for the typed Supplement~SX.Y numbers "
            f"({CITATIONS.name} is missing); run --update-citations once the "
            "pairings have been checked by hand")
        return out

    for num in sorted(out["cited"]):
        if num not in out["sections"]:
            continue                      # already reported above
        now = out["sections"][num]
        was = reviewed.get(num, {}).get("title")
        if was is None:
            out["new"].append(num)
            problems.append(
                f"Supplement~{num} is cited but is not in the reviewed "
                f"baseline; it currently denotes {now!r}. Confirm that is the "
                "intended section, then re-run with --update-citations")
        elif was != now:
            problems.append(
                f"Supplement~{num} now denotes {now!r} but the reviewed "
                f"baseline recorded {was!r}: a section moved and the typed "
                "number followed it")
    return out


def confirmatory_check(papers, macros: dict, crossed: dict,
                       problems: list) -> dict:
    """The Holm adjustment over C1 and C2, and the legacy six-family contrast.

    Both now render through macros that ``summarize_crossed_auxiliary.py``
    writes. The adjustment is re-derived here from the per-family vectors with
    this file's own ``holm``, so the number that is generated and the number
    that is checked do not share an implementation: agreement is evidence
    rather than a tautology.

    Any adjusted probability still typed into the prose is checked as well.
    Once the manuscript renders the macros instead, there will be none left to
    find, and that is the goal rather than a failure.
    """
    contrasts = crossed.get("contrasts") or {}
    if not all(c in contrasts for c in CONFIRMATORY) or not CROSSED.exists():
        return {}
    art = json.loads(CROSSED.read_text(encoding="utf-8"))
    fams = list(art["families"])
    raw = {c: contrasts[c]["p"] for c in CONFIRMATORY}
    adjusted = holm(raw)
    n = crossed["n"]
    out = {"raw": raw, "adjusted": adjusted, "n": n,
           "floor": min(1.0, 2.0 ** (1 - n)), "typed": [], "checks": {}}

    for c in CONFIRMATORY:
        compare("cross" + camel(c) + "PHolm",
                macros.get("cross" + camel(c) + "PHolm"), adjusted[c], 6,
                out["checks"], problems)
    compare("crossPFloor", macros.get("crossPFloor"), out["floor"], 6,
            out["checks"], problems)

    # The six families of the original submission. The *set* is a historical
    # fact and is read from the artefact that records it; the statistics over
    # it are recomputed here. It must stay a subset of what is on disk, or the
    # comparison the manuscript draws is not the one it describes.
    recorded = (art.get("confirmatory") or {}).get("legacy_families") or []
    legacy_fams = [f for f in recorded if f in fams]
    if recorded and len(legacy_fams) != len(recorded):
        problems.append(f"legacy family set {sorted(recorded)} is not a subset "
                        f"of the artefact's families {sorted(fams)}")
    refs = {"current": max(adjusted.values())}
    if len(legacy_fams) >= 2:
        keep = [fams.index(f) for f in legacy_fams]
        legacy = {}
        for c in CONFIRMATORY:
            vals = [art["estimates"][c]["values"][i] for i in keep]
            legacy[c] = summarize(vals, unit="protein family",
                                  name="Legacy" + camel(c),
                                  source=str(CROSSED.name),
                                  note="restricted to the original submission")
        legacy_adj = holm({c: r["p"] for c, r in legacy.items()})
        refs["legacy six"] = max(legacy_adj.values())
        out["legacy"] = {"families": legacy_fams,
                         "raw": {c: r["p"] for c, r in legacy.items()},
                         "adjusted": legacy_adj}
        compare("crossLegacyFamilies", macros.get("crossLegacyFamilies"),
                len(legacy_fams), 0, out["checks"], problems)
        compare("crossLegacyPFloor", macros.get("crossLegacyPFloor"),
                min(1.0, 2.0 ** (1 - len(legacy_fams))), 6,
                out["checks"], problems)
        for c in CONFIRMATORY:
            tag = "crossLegacy" + camel(c)
            compare(tag + "P", macros.get(tag + "P"), legacy[c]["p"], 6,
                    out["checks"], problems)
            compare(tag + "PHolm", macros.get(tag + "PHolm"), legacy_adj[c], 6,
                    out["checks"], problems)
            compare(tag + "Positive", macros.get(tag + "Positive"),
                    legacy[c]["positive"], 0, out["checks"], problems)
    out["references"] = refs

    for tex in papers:
        if not Path(tex).is_file():
            continue
        text = Path(tex).read_text(encoding="utf-8")
        # (?<![A-Za-z]) keeps "unadjusted" out: without it this matched the
        # tail of that word and reported an unadjusted p as a wrong Holm value.
        for m in re.finditer(r"(?<![A-Za-z])adjusted\s+\$p\s*=\s*([0-9.]+)\$",
                             text):
            typed = m.group(1)
            places = len(typed.split(".")[1]) if "." in typed else 0
            # Numerically, to half a unit in the last typed place, rather than
            # by formatting the reference and comparing strings. 0.03125 shown
            # to four places is an exact tie, and the manuscript rounds it up
            # to 0.0313 where Python's formatter rounds to even and gives
            # 0.0312; both say the same number, and a checker that called one
            # of them a disagreement would be reporting its own convention.
            tol = 0.5 * 10 ** -places + 1e-12
            hit = [k for k, v in refs.items() if abs(float(typed) - v) <= tol]
            out["typed"].append({"file": Path(tex).name, "value": typed,
                                 "matches": hit})
            if not hit:
                opts = ", ".join(f"{k} {v:.{places}f}" for k, v in refs.items())
                problems.append(
                    f"{Path(tex).name}: typed adjusted p={typed} matches "
                    f"neither Holm reference ({opts})")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path,
                   default=RESULTS / "family_inference_audit.json")
    p.add_argument("--macros", type=Path, default=MACROS)
    p.add_argument("--macros-crossed", type=Path, default=MACROS_CROSSED,
                   help="the crossed control's rendered macros (C1, C2)")
    p.add_argument("--macros-gain", type=Path, default=MACROS_GAIN,
                   help="the gain decomposition's rendered macros")
    p.add_argument("--macros-synthetic", type=Path, default=MACROS_SYNTH,
                   help="the S8.4 simulation's rendered macros")
    p.add_argument("--no-resimulate", action="store_true",
                   help="read the stored S8.4 artefact instead of re-running "
                        "the simulation (it takes seconds; prefer re-running)")
    p.add_argument("--tex-dir", type=Path, default=None,
                   help="also render the family-level permutation result as a "
                        "supplement table and macros (report/generated)")
    p.add_argument("--update-citations", action="store_true",
                   help="rewrite the reviewed Supplement~SX.Y baseline in "
                        "results/supplement_citations.json; do this only "
                        "after confirming that each pairing is intended")
    p.add_argument("--paper", type=Path, nargs="+",
                   default=[ROOT / "report" / "paper.tex",
                            ROOT / "report" / "supplement.tex"],
                   help="the manuscript files, for the hand-typed C4 grid")
    args = p.parse_args(argv)
    #: The top-level documents, kept so the set can be expanded again after
    #: this script's own emitters run. prose_documents skips a file that does
    #: not exist, and on a tree built from empty the per-cell grid is one of
    #: those until emit_design_cells writes it a few hundred lines below.
    paper_tops = list(args.paper)
    args.paper = prose_documents(args.paper)

    conds = {name: load_condition(pat) for name, pat in SOURCES.items()}
    for name, cond in conds.items():
        print(f"{name:<14s} {len(cond)} cells  ({SOURCES[name]})")
    macros = read_macros(args.macros)
    problems: list[str] = []

    pairing = pairing_report(conds)
    print(f"\npairing: {len(pairing['cells'])} cells common to all four "
          f"conditions, geometry {'consistent' if pairing['clean'] else 'INCONSISTENT'}")
    for prob in pairing["problems"]:
        print(f"    ! {prob}")
    problems += pairing["problems"]

    # The confirmatory contrasts and the decomposition, each against its own
    # generator's macro file. Their generators cannot audit themselves.
    extra = dict(macros)
    for path in (args.macros_crossed, args.macros_gain, args.macros_synthetic):
        extra.update(read_macros(path))
    crossed = crossed_check(extra, problems)
    if crossed:
        print(f"\ncrossed control: {crossed['n']} families, "
              f"{len(crossed['contrasts'])} contrasts, "
              f"{len(crossed['checks'])} macros checked")
        for label, resid in crossed["identities"].items():
            print(f"    {label:<40} max residual {resid:.3g} points")
    gain = gain_check(extra, problems)
    if gain:
        print(f"\ngain decomposition: {gain['n']} families, "
              f"{len(gain['components'])} components, "
              f"{len(gain['checks'])} macros checked")
        for label, resid in gain["identities"].items():
            print(f"    {label:<40} max residual {resid:.3g} points")
    confirm = confirmatory_check(args.paper, extra, crossed, problems)
    if confirm:
        raw = ", ".join(f"{k} {v:.6g}" for k, v in confirm["raw"].items())
        print(f"\nconfirmatory pair: raw {raw}; Holm adjusted "
              f"{max(confirm['adjusted'].values()):.6g} "
              f"(floor {confirm['floor']:.6g} at n={confirm['n']}); "
              f"{len(confirm['checks'])} macros checked")
        leg = confirm.get("legacy")
        if leg:
            print(f"    legacy {len(leg['families'])} families "
                  f"({', '.join(sorted(leg['families']))}): raw "
                  f"{max(leg['raw'].values()):.6g}, Holm adjusted "
                  f"{max(leg['adjusted'].values()):.6g}")
        for t in confirm["typed"]:
            print(f"    still typed in {t['file']}: adjusted p={t['value']} "
                  f"-> {', '.join(t['matches']) or 'NO MATCH'}")
        if not confirm["typed"]:
            print("    no adjusted p typed into the prose; both render "
                  "from macros")
    synth = synthetic_check(args.paper, extra, problems,
                            resimulate=not args.no_resimulate)
    if synth.get("cells"):
        print(f"\nsynthetic separation (S8.4, {synth['source']}): "
              f"{len(synth['cells'])} cells over {synth['seeds']} seeds, "
              f"{len(synth['checks'])} macros checked")
        for t in synth["typed"]:
            if not t["match"]:
                print(f"    {t['file']} ({t['where']}): typed {t['value']} "
                      f"against {t['expected']}")
        typed = len(synth["typed"])
        print(f"    {typed} literal(s) still typed into the prose"
              if typed else "    the prose renders from macros")

    # The coverage check runs at the end of this function, not here. It
    # compares what the documents read against what is on disk, and this
    # script is one of the writers: run before its own emitters it reported
    # four of its own outputs as missing inputs, and a fifth as a PARKED
    # entry for a file that no longer exists. See the call below.

    # A registered sentence the artefacts have falsified is a live false
    # claim to a reader, not a parked state with a stated reason, so this
    # fails the gate rather than being listed. Going green is then the signal
    # that the prose was fixed, which beats anybody's report that it was.
    stale = stale_claim_check(args.paper, problems)
    flagged = [c for c in stale["claims"] if c["stale"]]
    print(f"\nregistered claims: {len(stale['claims'])} checked against the "
          f"artefacts, {len(flagged)} contradicted by what is on disk")

    cites = citation_check(args.paper, problems,
                           update=args.update_citations)
    if args.update_citations:
        print(f"\nwrote the reviewed Supplement~SX.Y baseline to "
              f"{CITATIONS.relative_to(ROOT)} "
              f"({len(cites['cited'])} numbers)")
    elif cites["sections"]:
        # Sites and distinct numbers are both reported because they differ by
        # a factor of nearly two, and a reader comparing this line with a grep
        # for "Supplement~S" would otherwise conclude that half the citations
        # go unchecked. Every site is checked; they are checked through the
        # number they name, so the smaller count is how many lookups happen,
        # not how much of the paper is covered.
        sites = sum(len(v) for v in cites["cited"].values())
        print(f"\nsupplement cross-references: {sites} typed citation sites "
              f"naming {len(cites['cited'])} distinct section numbers, "
              f"against {len(cites['sections'])} built sections "
              f"(authority: supplement.toc)")
        if cites["cited"]:
            print("    these are plain text, not \\ref: LaTeX "
                  "cannot check them")
        else:
            print("    none are typed any more; they resolve through "
                  "\\ref and the build checks them")

    # The C4 grid check also runs at the end, with the emitters. It reads the
    # grid out of whichever document holds it, and since the supplement
    # started inputting generated/table_design_cells that document is written
    # by this script. See the call below.

    records: list[dict] = []
    campaigns = {len(art["arms"]["stl"]["recall"])
                 for cond in conds.values() for art in cond.values()}

    # --- the manuscript's family-level statistics --------------------------
    for arm in ("mt", "pooled"):
        cells = {name: cell_means(cond, arm) for name, cond in conds.items()}
        fams = {name: to_families(c) for name, c in cells.items()}
        label = arm.capitalize() if arm == "pooled" else "Mt"

        for cond_name, base in (("uniform", f"{label}Uniform"),
                                ("withheld", f"{label}Withheld")):
            rec = summarize(fams[cond_name].values(), unit="protein family",
                            name=base, source=SOURCES[cond_name],
                            note=f"{arm} - stl, {cond_name} history")
            rec["families"] = fams[cond_name]
            rec["macros"] = check_macro(rec, base, macros, problems)
            records.append(rec)

        keys = sorted(fams["uniform"])
        rec = summarize([fams["uniform"][k] - fams["withheld"][k] for k in keys],
                        unit="protein family", name=f"{label}DesignChange",
                        source="winleak_* vs win32_*",
                        note=f"{arm} - stl, uniform minus withheld")
        rec["families"] = {k: fams["uniform"][k] - fams["withheld"][k] for k in keys}
        rec["macros"] = check_macro(rec, f"{label}DesignChange", macros, problems)
        records.append(rec)

        ckeys = sorted(set(cells["uniform"]) & set(cells["withheld"]))
        rec = summarize([cells["uniform"][k] - cells["withheld"][k] for k in ckeys],
                        unit="configuration", name=f"{label}DesignChangeCell",
                        source="winleak_* vs win32_*",
                        note="secondary figure: two budgets on one family are "
                             "not independent")
        rec["pairing"] = positional_pairing_check(cells["uniform"],
                                                  cells["withheld"])
        if not rec["pairing"]["aligned"]:
            problems.append(f"{label}DesignChangeCell: positional pairing does "
                            "not agree with pairing by (family, budget)")
        rec["macros"] = check_macro(rec, f"{label}DesignChangeCell", macros, problems)
        records.append(rec)

        # --- the permutation experiment, same rules ------------------------
        for null, null_name in (("uniform_q0", "Q0"), ("uniform_shuf", "Shuf")):
            if not fams[null]:
                continue
            keys = sorted(set(fams["uniform"]) & set(fams[null]))
            rec = summarize([fams["uniform"][k] - fams[null][k] for k in keys],
                            unit="protein family",
                            name=f"{label}Gvalue{null_name}",
                            source=f"winleak_* vs {SOURCES[null]}",
                            note="value of the auxiliary activities: measured "
                                 "minus " + ("Gaussian null" if null == "uniform_q0"
                                             else "permutation null"))
            rec["families"] = {k: fams["uniform"][k] - fams[null][k] for k in keys}
            records.append(rec)
            # The arm's own level under the null, which is what "pooled pays a
            # selection penalty even with no information" is read off.
            rec_null = summarize(fams[null].values(), unit="protein family",
                                 name=f"{label}Under{null_name}",
                                 source=SOURCES[null],
                                 note=f"{arm} - stl under the null alone")
            rec_null["families"] = fams[null]
            records.append(rec_null)
        if fams["uniform_shuf"] and fams["uniform_q0"]:
            keys = sorted(fams["uniform_shuf"])
            # G under the permutation minus G under the Gaussian null, which
            # is the same number as (Gaussian - permutation) at arm level with
            # the sign the quantity is quoted in: how much of the measured
            # value survives destroying the column's *shape* as well as its
            # information. Near zero means the nulls agree, so the value is
            # information and not a distributional artefact.
            rec = summarize([fams["uniform_q0"][k] - fams["uniform_shuf"][k]
                             for k in keys], unit="protein family",
                            name=f"{label}NullDifference",
                            source="sdrefu_*_shuf vs sdrefu_*_q0",
                            note="G(permutation) - G(Gaussian): is the null a "
                                 "distributional artefact?")
            records.append(rec)

    # --- report -------------------------------------------------------------
    print(f"\neach budget cell averages {sorted(campaigns)} campaigns; "
          "no cross-family statistic below uses that as its n")
    print(f"\n{'quantity':<24}{'unit':<18}{'n':>3}{'estimate':>10}{'sem':>8}"
          f"{'95% CI':>20}{'sign':>7}{'p':>8}{'floor':>7}{'p(t)':>8}")
    for rec in records:
        lo, hi = rec["ci95"]
        print(f"{rec['name']:<24}{rec['unit']:<18}{rec['n']:>3}"
              f"{rec['estimate']:>+10.2f}{rec['sem']:>8.2f}"
              f"{f'[{lo:+.2f}, {hi:+.2f}]':>20}"
              f"{f'{rec['positive']}/{rec['n']}':>7}"
              f"{rec['p']:>8.3f}{rec['p_floor']:>7.3f}"
              f"{rec['p_ttest']:>8.3f}")

    # How many families there are is read off the artefacts rather than fixed
    # at six, so adding one does not trip this check. What the check is for
    # survives: every record claiming the family unit must span the same
    # families, so one that quietly dropped a family still shows up as short.
    family_n = [r["n"] for r in records if r["unit"] == "protein family"]
    expected_n = max(family_n) if family_n else 0
    bad_unit = [r for r in records
                if r["unit"] == "protein family" and r["n"] != expected_n]
    for rec in bad_unit:
        problems.append(f"{rec['name']}: claims the family unit but n={rec['n']}"
                        f", against {expected_n} families in the artefacts")

    checked = (sum(len(r.get("macros", {})) for r in records)
               + len(crossed.get("checks", {})) + len(gain.get("checks", {}))
               + len(confirm.get("checks", {}))
               + len(synth.get("checks", {})))
    print(f"\n{checked} rendered macros checked against the artefacts")
    # Emit first, then check coverage. This script writes four of the files
    # the documents input, so a coverage check that ran before its own
    # emitters was asking whether work it had not done yet was done. On a
    # warm tree the files were left over from the previous run and it looked
    # correct; from an empty report/generated it failed the documented
    # rebuild two stages from the end.
    if args.tex_dir:
        for path in (emit_permutation(records, args.tex_dir)
                     + emit_design_family(records, conds, args.tex_dir)
                     + emit_design_cells(conds, args.tex_dir)):
            print(f"wrote {path}")

    # Expanded again now that the emitters have run, so the document set
    # includes the files this script just wrote. Built from empty, the first
    # expansion could not see generated/table_design_cells and the grid check
    # reported, correctly for what it could observe, that its subject had
    # gone missing.
    table = design_table_check(prose_documents(paper_tops), conds, problems)
    if table["rows"]:
        print(f"\nC4 table ({table['found_in']}): {table['cells']} typed "
              f"cells in {table['rows']} rows"
              + (" all reproduce" if not table["problems"] else " checked"))
        for prob in table["problems"]:
            print(f"    ! {prob}")

    cover = coverage_check([ROOT / "report" / "paper.tex",
                            ROOT / "report" / "supplement.tex"], problems)
    print(f"\ngenerated files: {len(cover['read'])} of {cover['produced']} "
          f"are input by a document, {len(cover['orphans'])} are not "
          f"({len(PARKED)} parked with a reason)")
    if cover["dangling"] or cover["unwritten"]:
        print(f"    {len(cover['dangling'])} inputs missing, "
              f"{len(cover['unwritten'])} inputs that no script writes")
    if cover["pending"]:
        print(f"    {len(cover['pending'])} not yet written by a later stage "
              f"of regenerate_report.py: {', '.join(sorted(cover['pending']))}")

    if problems:
        print(f"{len(problems)} problems:")
        for prob in problems:
            print(f"    ! {prob}")
    else:
        print("no disagreement between the manuscript and the artefacts")

    args.out.write_text(json.dumps(
        {"campaigns_per_cell": sorted(campaigns), "pairing": pairing,
         "design_table": table, "crossed": crossed, "gain": gain,
         "confirmatory": confirm, "synthetic": synth, "citations": cites, "coverage": cover, "stale_claims": stale,
         "macros_checked": checked, "problems": problems,
         "clean": not problems, "records": records}, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
