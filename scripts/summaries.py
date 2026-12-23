"""Structured summaries of every reported result, and the LaTeX generated from them.

    python scripts/summaries.py --json results/summaries.json \
        --tex-dir report/generated

    saved campaign outcomes  ->  structured summaries  ->  LaTeX tables + macros

The previous check searched the manuscript for a formatted number. That passes
even when the right number sits in the wrong row, and it cannot catch a stale
table at all. This replaces it: every table and every headline number in the
abstract is generated from one list of summary records, so changing an
underlying result updates the table and the headline together or not at all.

A summary record carries everything needed to read the number without the
surrounding prose:

    experiment        which artefact group it came from
    contrast          the model comparison, e.g. "mt - stl"
    history           "uniform" or "withheld"
    budget            the assay budget, or a range
    metric            what is measured, e.g. "top-10 recall (points)"
    unit              the aggregation unit: campaign, configuration, family, block
    n                 how many units
    estimate, sem, ci the value and its uncertainty
    test              which test, its p, and whether it was exact
    source            the artefact glob it was computed from

Rounding happens only at render time. The macros are written as
``\newcommand`` so that a headline in the abstract and the cell in the table
are the same number by construction.
"""

from __future__ import annotations

import argparse
import collections
import glob as globmod
import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


# ---------------------------------------------------------------------------
# the record

def record(*, experiment, contrast, history, budget, metric, unit, values,
           source, test="wilcoxon signed-rank, two-sided", name=None):
    """One summary. ``values`` is the per-unit vector the estimate is over.

    ``p`` is computed from the test ``test`` names. Until the October audit it
    was always the signed-rank p, including on the sixteen within-block records
    that name a paired t -- a label that disagreed with its own number. Both
    are kept, since the two answer the same question differently and the
    evidence package carries the record rather than a rendered string.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    sem = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    half = float(student_t.ppf(0.975, n - 1) * sem) if n > 1 else 0.0
    zeros = int((x == 0.0).sum())
    nz = np.abs(x[x != 0.0])
    ties = int(len(nz) - len(np.unique(nz)))
    # Named exact_test, not exact: this file now also defines an exact()
    # renderer, and a local bool of the same name would shadow it inside this
    # function for any later edit that reached for it.
    exact_test = bool(zeros == 0 and ties == 0 and 0 < n <= 50)
    # Ties and zeros put the exact signed-rank distribution out of reach, and
    # the conventions for what to do instead disagree in the third decimal --
    # enough to move a p across 0.05, as the one tie in `mtDesignChangeCell`
    # does. The rule is named here rather than left to a library default:
    # exact when it is available, otherwise the normal approximation with a
    # continuity correction, which is the conservative of the two.
    if not np.any(x != 0):
        p_rank = 1.0
    elif exact_test:
        p_rank = float(wilcoxon(x, method="exact").pvalue)
    else:
        p_rank = float(wilcoxon(x, method="approx", correction=True).pvalue)
    p_t = float(ttest_1samp(x, 0.0).pvalue) if n > 1 else 1.0
    p = p_t if test.startswith("paired t-test") else p_rank
    exact_test = exact_test and not test.startswith("paired t-test")
    return {
        "name": name, "experiment": experiment, "contrast": contrast,
        "history": history, "budget": budget, "metric": metric,
        "unit": unit, "n": n,
        "estimate": float(x.mean()), "sem": sem,
        "ci95": [float(x.mean() - half), float(x.mean() + half)],
        "positive": int((x > 0).sum()),
        "test": test, "p": p, "p_exact": exact_test,
        "p_signed_rank": p_rank, "p_ttest": p_t,
        "zeros": zeros, "ties": ties,
        "p_floor": min(1.0, 2.0 ** (1 - n)),
        "source": source,
    }


# ---------------------------------------------------------------------------
# readers

def load(pattern):
    return [json.loads(Path(f).read_text(encoding="utf-8"))
            for f in sorted(globmod.glob(str(RESULTS / pattern)))]


#: Blocks whose uncertainty-scaling sweep the manuscript quotes. Only CYP is
#: listed because only the CYP sweep is cited; JAK has the same files and
#: would need one more entry, not more code. A block emitted here but cited
#: nowhere would be a generated number no reader ever sees, which is the
#: thing this project keeps finding.
SCALE_SWEEP_BLOCKS = ("cyp",)

#: ``sdscale_<block>_<c>.json``. The ``floor`` companion file is deliberately
#: not matched: it is not a point on the c grid.
_SCALE_FILE = r"sdscale_{block}_(\d+(?:\.\d+)?)$"


def _c_text(c: float) -> str:
    """A scaling factor as the manuscript writes it: 1.5, not 1.50; 20, not 20.0."""
    return f"{c:g}"


def scale_sweep(block: str) -> list[tuple[float, np.ndarray]]:
    """Every scaled STL run for one block, against its own c = 1 baseline.

    The contrast is the same one ``scaleMatched*`` uses, elementwise against
    c = 1 and scaled to points, so a sweep entry at c = 0.80 reproduces that
    record exactly. That agreement is the calibration: a reader can check this
    derivation against a number the paper already carries.

    A file whose recall vector does not line up with the baseline raises
    rather than being skipped. Skipping would quietly shrink the grid the
    maximum is taken over, and the manuscript states that range.
    """
    base_path = RESULTS / f"sdscale_{block}_1.00.json"
    if not base_path.exists():
        return []
    base = np.asarray(json.loads(base_path.read_text(encoding="utf-8"))
                      ["arms"]["stl"]["recall"], dtype=float)
    pattern = re.compile(_SCALE_FILE.format(block=re.escape(block)))
    points = []
    for path in sorted(RESULTS.glob(f"sdscale_{block}_*.json")):
        m = pattern.fullmatch(path.stem)
        if not m:
            continue
        v = np.asarray(json.loads(path.read_text(encoding="utf-8"))
                       ["arms"]["stl"]["recall"], dtype=float)
        if v.shape != base.shape:
            raise SystemExit(
                f"{path.name} has {v.shape[0]} campaigns against the "
                f"baseline's {base.shape[0]}; the sweep cannot be compared "
                "elementwise and the maximum would be taken over a grid "
                "smaller than the one the manuscript names")
        points.append((float(m.group(1)), (v - base) * 100.0))
    return points


def contrast_vec(d, arm, baseline="stl"):
    arms = d.get("arms") or {}
    if arm not in arms or baseline not in arms:
        return None
    a, b = arms[arm].get("recall"), arms[baseline].get("recall")
    if a is None or b is None:
        return None
    return (np.asarray(a, float) - np.asarray(b, float)) * 100.0


def per_family(rows, arm):
    agg = collections.defaultdict(list)
    for d in rows:
        v = contrast_vec(d, arm)
        if v is not None:
            agg[d["family"]].append(float(v.mean()))
    return {k: float(np.mean(v)) for k, v in agg.items()}


# ---------------------------------------------------------------------------
# the summaries

def build() -> list[dict]:
    out = []
    uni, wit = load("winleak_*.json"), load("win32_*.json")

    for arm in ("mt", "pooled"):
        fu, fw = per_family(uni, arm), per_family(wit, arm)
        if not fu or not fw:
            continue
        keys = sorted(fu)
        for label, vec, src in (
                ("uniform", [fu[k] for k in keys], "results/winleak_*.json"),
                ("withheld", [fw[k] for k in keys], "results/win32_*.json")):
            out.append(record(
                name=f"{arm}{label.capitalize()}",
                experiment="window grid", contrast=f"{arm} - stl",
                history=label, budget="55-300", metric="top-10 recall (points)",
                unit="protein family", values=vec, source=src))
        out.append(record(
            name=f"{arm}DesignChange",
            experiment="window grid", contrast=f"{arm} - stl, uniform - withheld",
            history="both", budget="55-300", metric="top-10 recall (points)",
            unit="protein family", values=[fu[k] - fw[k] for k in keys],
            source="results/winleak_*.json vs results/win32_*.json"))
        # The same contrast one level down, reported only as a secondary
        # figure: two budgets on one family are not independent.
        cu = [float(contrast_vec(d, arm).mean()) for d in uni
              if contrast_vec(d, arm) is not None]
        cw = [float(contrast_vec(d, arm).mean()) for d in wit
              if contrast_vec(d, arm) is not None]
        out.append(record(
            name=f"{arm}DesignChangeCell",
            experiment="window grid", contrast=f"{arm} - stl, uniform - withheld",
            history="both", budget="55-300", metric="top-10 recall (points)",
            unit="configuration", values=np.array(cu) - np.array(cw),
            source="results/winleak_*.json vs results/win32_*.json"))

    # Null controls, from sdref (not auxq -- different experiment, 8 seeds).
    for block, budget in (("jak", 300), ("cyp", 111)):
        for q, qlabel in ((0.0, "randomized"), (1.0, "measured")):
            f = RESULTS / f"sdref_{block}_{q:.1f}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            for arm in ("mt", "pooled"):
                v = contrast_vec(d, arm)
                if v is None:
                    continue
                out.append(record(
                    name=f"null{block.capitalize()}{arm.capitalize()}"
                         f"{'Rand' if q == 0 else 'Real'}",
                    experiment="null control", contrast=f"{arm} - stl",
                    history="withheld", budget=budget,
                    metric="top-10 recall (points)", unit="campaign",
                    values=v, source=f"results/sdref_{block}_{q:.1f}.json",
                    test="paired t-test within block"))

    # The mechanism decomposition. `mt_r0` is the joint model with the task
    # covariance forced to zero and the shared hyperparameters still refitted,
    # so any gain it shows cannot be cross-target transfer.
    for block in ("jak", "cyp"):
        f = RESULTS / f"mech_{block}_q0.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        for arm in ("mt_r0", "mt", "pooled"):
            v = contrast_vec(d, arm)
            if v is None:
                continue
            out.append(record(
                name=f"mech{block.capitalize()}"
                     # "MtRZero", not "MtR0": a digit cannot appear in a LaTeX
                     # control sequence, so \valMechJakMtR0 parses as
                     # \valMechJakMtR followed by a stray 0 and \newcommand
                     # fails. Macro names must stay alphabetic.
                     + {"mt_r0": "MtRZero", "mt": "Mt", "pooled": "Pooled"}[arm],
                experiment="mechanism decomposition",
                contrast=f"{arm} - stl, randomized auxiliary",
                history="withheld", budget=d.get("budget"),
                metric="top-10 recall (points)", unit="campaign", values=v,
                source=f"results/mech_{block}_q0.json",
                test="paired t-test within block"))

    # (the sweep reader is SCALE_SWEEP_BLOCKS / scale_sweep, defined below)
    # The scale-matched baseline, as a difference against its own c = 1 run.
    for block, scale in (("jak", "0.80"), ("cyp", "0.80")):
        base = RESULTS / f"sdscale_{block}_1.00.json"
        test = RESULTS / f"sdscale_{block}_{scale}.json"
        if not (base.exists() and test.exists()):
            continue
        b = json.loads(base.read_text(encoding="utf-8"))
        t = json.loads(test.read_text(encoding="utf-8"))
        v = (np.asarray(t["arms"]["stl"]["recall"], float)
             - np.asarray(b["arms"]["stl"]["recall"], float)) * 100.0
        out.append(record(
            name=f"scaleMatched{block.capitalize()}",
            experiment="scale-matched baseline",
            contrast=f"stl at c={scale} - stl at c=1",
            history="withheld", budget=t.get("budget"),
            metric="top-10 recall (points)", unit="campaign", values=v,
            source=f"results/sdscale_{block}_{{1.00,{scale}}}.json",
            test="paired t-test within block"))

    # The whole sweep, not the one matched point above. The main text says
    # the best scaled baseline across every tested c is still negligible,
    # which is a maximum over a grid and therefore a different quantity from
    # the gain at any single c. It was typed by hand until this was written.
    for block in SCALE_SWEEP_BLOCKS:
        sweep = scale_sweep(block)
        if not sweep:
            continue
        c_best, best = max(sweep, key=lambda cv: float(cv[1].mean()))
        grid = [c for c, _ in sweep]
        rec = record(
            name=f"scaleSweepBest{block.capitalize()}",
            experiment="scale sweep, best point",
            # The selection is in the name and in this string, because the
            # recurring failure here is a macro whose value is right and whose
            # scope is narrower than the sentence citing it. The p and the
            # interval below are conditional on the selected c and are not a
            # test over the sweep; the manuscript cites the estimate.
            contrast=(f"stl at the best of {len(sweep)} tested c "
                      f"(c={_c_text(c_best)}) - stl at c=1"),
            history="withheld", budget=None,
            metric="top-10 recall (points)", unit="campaign", values=best,
            source=f"results/sdscale_{block}_*.json",
            test="paired t-test within block")
        # The grid itself, so the sentence can name the range and the point
        # it was reached at without typing either. These ride on the record
        # rather than being recomputed at render time, so results/summaries
        # .json carries them for anyone checking the claim from the package.
        rec["scale_c"] = c_best
        rec["scale_lo"] = min(grid)
        rec["scale_hi"] = max(grid)
        rec["scale_points"] = len(grid)
        out.append(rec)

    return out


# ---------------------------------------------------------------------------
# rendering

def fmt(x, places=2, signed=True):
    s = f"{x:+.{places}f}" if signed else f"{x:.{places}f}"
    return f"${s}$"


#: Enough digits for any floor this study can reach, and short of the fifty-odd
#: a non-dyadic double carries. Shared value with the other five generators.
EXACT_MAX_DECIMALS = 20


def exact(p: float) -> str:
    """A probability at full precision, trailing zeros removed.

    Rounded to three decimals the exact two-sided floor at seven families
    reads 0.016 beside a floor of 0.015625, and a reader concludes the result
    is near the floor rather than on it. That inverts what the number means: a
    p on its floor is the smallest value the test can return, so it reports
    that the families agreed and says nothing about effect size.

    The convention is shared with scripts/family_inference_audit.py,
    scripts/revision_controls_tables.py, scripts/decompose_design.py,
    scripts/decompose_gain.py and scripts/summarize_auxiliary_count.py. It
    goes through Decimal rather than a wider fixed format, because a width has
    to be chosen for the deepest floor in the study and silently truncates
    anything deeper: ``.10f`` renders the cell-level floor 2/2**14 as
    0.0001220703 and drops the trailing 125. Substituting a wider width for a
    narrow one moves that trap rather than removing it.
    """
    text = format(Decimal(p).normalize(), "f")
    frac = text.split(".")[1] if "." in text else ""
    return text if len(frac) <= EXACT_MAX_DECIMALS else f"{p:.3f}"


def render_p(p: float, floor: float | None) -> str:
    """Three decimals, unless p sits on the floor it could equal.

    ``floor`` is passed only for records whose p came from the *exact*
    signed-rank distribution, which is the only place a reachable floor
    exists. Every record here carries ``p_floor`` regardless, so handing this
    function that value unconditionally would be the obvious port and the
    wrong one: at n = 128 the floor is 2**-127, and a p that underflowed to
    0.0 under the normal approximation would compare as sitting on it and
    render as ``0`` rather than ``0.000``. No record does that today, the
    smallest being 1.9e-18, so the fault would have been latent rather than
    visible.
    """
    if floor is not None and p <= floor * (1.0 + 1e-9):
        return exact(p)
    return f"{p:.3f}"


def p_of(s: dict) -> str:
    """The rendered p for one summary record, floor-aware."""
    return render_p(s["p"], s["p_floor"] if s["p_exact"] else None)


def macros(summaries) -> str:
    """One \\newcommand per named summary, so the abstract and the table
    cannot drift apart."""
    lines = ["% Generated by scripts/summaries.py -- do not edit.",
             "% Each macro is rendered from the same summary record that",
             "% produces the corresponding table cell.", ""]
    for s in summaries:
        if not s["name"]:
            continue
        base = s["name"][0].upper() + s["name"][1:]
        lines.append(f"\\newcommand{{\\val{base}}}{{{fmt(s['estimate'])}}}")
        lines.append(f"\\newcommand{{\\sem{base}}}{{${s['sem']:.2f}$}}")
        lines.append(
            f"\\newcommand{{\\ci{base}}}{{$[{s['ci95'][0]:+.2f},"
            f"{s['ci95'][1]:+.2f}]$}}")
        lines.append(f"\\newcommand{{\\n{base}}}{{{s['n']}}}")
        lines.append(f"\\newcommand{{\\pos{base}}}"
                     f"{{{s['positive']}/{s['n']}}}")
        lines.append(f"\\newcommand{{\\p{base}}}{{${p_of(s)}$}}")
        # A sweep record also carries the grid it was maximised over. The
        # sentence quoting the maximum names the range and the point it
        # occurs at, and both were typed by hand beside the value until now.
        if "scale_c" in s:
            lines.append(f"\\newcommand{{\\c{base}}}"
                         f"{{{_c_text(s['scale_c'])}}}")
            lines.append(f"\\newcommand{{\\lo{base}}}"
                         f"{{{_c_text(s['scale_lo'])}}}")
            lines.append(f"\\newcommand{{\\hi{base}}}"
                         f"{{{_c_text(s['scale_hi'])}}}")
        lines.append("")
    return "\n".join(lines) + "\n"


def table_design(summaries) -> str:
    by = {s["name"]: s for s in summaries if s["name"]}
    need = ["mtWithheld", "mtUniform", "pooledWithheld", "pooledUniform",
            "mtDesignChange", "pooledDesignChange"]
    if any(k not in by for k in need):
        return ""
    rows = [r"\begin{tabular}{llrrrrr}", r"\toprule",
            r"Arm & History & Mean & SEM & 95\% CI & Families $>0$ & $p$ \\",
            r"\midrule"]
    for arm in ("mt", "pooled"):
        for hist in ("Withheld", "Uniform"):
            s = by[f"{arm}{hist}"]
            rows.append(
                f"\\{arm}{{}} & {hist.lower()} & {fmt(s['estimate'])} & "
                f"${s['sem']:.2f}$ & "
                f"$[{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]$ & "
                f"{s['positive']}/{s['n']} & ${p_of(s)}$ \\\\")
        s = by[f"{arm}DesignChange"]
        rows.append(
            f" & \\emph{{change}} & {fmt(s['estimate'])} & ${s['sem']:.2f}$ & "
            f"$[{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]$ & "
            f"{s['positive']}/{s['n']} & ${p_of(s)}$ \\\\")
        if arm == "mt":
            rows.append(r"\midrule")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--tex-dir", type=Path, default=None)
    # --check is gone. It searched the manuscript for any two-decimal number
    # equal to a summary estimate, which fired on a minipage width and on
    # values that merely coincided with unrelated records, and stayed silent
    # on hand-typed numbers in the same sentence that matched nothing. With
    # the tables generated it also fired seven times on machine-written
    # output that cannot drift. Macros are checked by name instead, in
    # scripts/family_inference_audit.py. Retired 2026-12-22.
    args = p.parse_args(argv)

    summaries = build()
    if not summaries:
        raise SystemExit("no artefacts found; nothing to summarise.")

    print(f"{len(summaries)} summary records\n")
    print(f"  {'name':<24}{'unit':<16}{'n':>4}{'estimate':>11}{'sem':>8}"
          f"{'p':>9}{'exact':>7}")
    print("  " + "-" * 80)
    for s in summaries:
        print(f"  {str(s['name']):<24}{s['unit']:<16}{s['n']:>4}"
              f"{s['estimate']:>+11.3f}{s['sem']:>8.3f}{s['p']:>9.4f}"
              f"{'yes' if s['p_exact'] else 'no':>7}")

    if args.tex_dir:
        args.tex_dir.mkdir(parents=True, exist_ok=True)
        (args.tex_dir / "macros.tex").write_text(macros(summaries),
                                                 encoding="utf-8")
        t = table_design(summaries)
        if t:
            (args.tex_dir / "table_design.tex").write_text(t, encoding="utf-8")
        print(f"\nwrote {args.tex_dir}/macros.tex"
              + (f" and table_design.tex" if t else ""))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
