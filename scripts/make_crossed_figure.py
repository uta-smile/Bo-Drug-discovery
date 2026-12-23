"""Emit the crossed fitting-conditioning interaction figure from the audited summary.

Reads the same results/crossed_auxiliary_v1/<stage>/summary.json that
summarize_crossed_auxiliary.py writes the Table 1 numbers from, so the figure
cannot drift from the table: the arm-mean and interaction intervals are
recomputed with the same family-level t interval and checked against the
estimates stored in the summary. Writes
report/generated/fig_crossed_interaction.tex (TikZ body only; the figure
environment and caption stay in paper.tex).

Encoding, shared by both panels: black markers are family-level means with 95%
t intervals over the families the summary holds; grey dots are individual
families. Panel (a)
separates the two fitting types by marker (filled = measured, open = permuted)
and line (solid / dashed); panel (b) uses no dashes, so no style means two
things.

    python scripts/make_crossed_figure.py [--stage full]
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
# Display order, never the list of families. Which families exist is a property
# of the summary being plotted, and ``families_in`` reads it from there. Taking
# the row list from this constant instead would drop a family the summary holds
# out of panel (b) while the mean beside it went on counting that family, and
# every mark still rendered, so nothing would say so.
ORDER = ["cathepsin", "cyp", "dpp", "hdac", "jak", "mmp", "pi3k"]
# Cathepsin leads, so panel (b) runs in the same sequence as Table 1, which
# takes its row order from BUDGETS in summarize_crossed_auxiliary.py. A family
# absent from this list still plots -- families_in appends it -- so this fixes
# where cathepsin sits, not whether it appears.
LABEL = {"pi3k": "PI3K"}


def families_in(report: dict) -> list[str]:
    """Families of ``report``: those ``ORDER`` names, in its order, then the rest."""
    present = set(report["families"])
    ordered = [f for f in ORDER if f in present]
    return ordered + sorted(present.difference(ordered))

# Geometry in mm. Both panels share one y-scale so magnitudes compare directly.
Y_LO, Y_HI = -15.0, 25.0
Y_MM = 45.0                      # millimetres spanned by the y range
TICKS = (-10, 0, 10, 20)
# panel (a): y axis at x=0, conditioning types at X_COND, fitting types offset
X_A_END = 58.0
X_COND = {"M": 13.0, "P": 45.5}  # measured, permuted conditioning
FIT_DX = {"M": -2.5, "P": 2.5}   # measured-fit series left, permuted-fit right
FAM_DX = 1.7                     # family dots sit just outside their series
# panel (b): y axis at XB, one slot per family and then the mean. The slots are
# generated from the family count rather than listed, so a seventh family takes
# a seventh slot. A fixed list would have been consumed by zip() against the
# family list, which drops the surplus family silently at whichever end is
# shorter. At six families this reproduces [6, 14, 22, 30, 38, 46], 56 and 62.
XB = 74.0
X_FAM0, X_FAM_STEP = 6.0, 8.0      # first family slot, and the spacing between
X_MEAN_GAP, X_END_PAD = 10.0, 6.0  # mean past the last family, axis past the mean


def panel_b_geometry(n: int) -> tuple[list[float], float, float]:
    """Family slots, the mean's slot and the axis end, for ``n`` families."""
    x_fam = [X_FAM0 + X_FAM_STEP * i for i in range(n)]
    x_mean = x_fam[-1] + X_MEAN_GAP
    return x_fam, x_mean, x_mean + X_END_PAD

FAM_R, MEAN_R = 0.55, 0.9        # marker radii (mm)
CAP = 0.9                        # half-width of interval caps (mm)


def ymm(v: float) -> float:
    return (v - Y_LO) * Y_MM / (Y_HI - Y_LO)


def fmt_tick(v: int) -> str:
    return "0" if v == 0 else f"{v:+d}"


def fmean(values):
    """Exactly-rounded mean; see the identical note in summarize_crossed_auxiliary.

    math.fsum is order-independent and np.mean is not, so a cross-family mean
    must use it or the figure shifts in the last bit when the family display
    order changes -- and then check() is comparing two differently-rounded
    numbers against the summary.
    """
    v = [float(x) for x in values]
    return math.fsum(v) / len(v)


def fstd(values, ddof=1):
    """Sample standard deviation on the same exactly-rounded footing as fmean."""
    v = [float(x) for x in values]
    m = fmean(v)
    return math.sqrt(math.fsum((x - m) ** 2 for x in v) / (len(v) - ddof))


def ci95(values) -> tuple[float, float, float]:
    """Family-level mean and 95% t interval, as in summarize_crossed_auxiliary.estimate.

    Same fsum arithmetic as that function, so the two agree bit for bit and
    check() below compares like with like.
    """
    v = [float(x) for x in values]
    m = fmean(v)
    half = float(t.ppf(0.975, len(v) - 1) * fstd(v) / math.sqrt(len(v)))
    return m, m - half, m + half


def check(name: str, ours, stored) -> None:
    got = (ours[0], ours[1], ours[2])
    want = (stored["mean"], *stored["ci95"])
    if max(abs(a - b) for a, b in zip(got, want)) > 1e-9:
        raise SystemExit(f"{name}: figure {got} disagrees with summary {want}")


def y_axis(w, x0: float, label: str) -> None:
    w(f"  \\draw[ax] ({x0:.1f},{ymm(Y_LO):.2f}) -- ({x0:.1f},{ymm(Y_HI):.2f});")
    for v in TICKS:
        w(f"  \\draw[ax] ({x0:.1f},{ymm(v):.2f}) -- ({x0-1.2:.1f},{ymm(v):.2f});")
        w(f"  \\node[anchor=east,font=\\small,inner sep=0.6mm] at ({x0-1.2:.1f},{ymm(v):.2f}) "
          f"{{${fmt_tick(v)}$}};")
    w(f"  \\node[rotate=90,font=\\small] at ({x0-11.5:.1f},{ymm((Y_LO+Y_HI)/2):.2f}) {{{label}}};")


def interval(w, x: float, lo: float, hi: float) -> None:
    w(f"  \\draw[bar] ({x:.2f},{ymm(lo):.2f}) -- ({x:.2f},{ymm(hi):.2f});")
    for v in (lo, hi):
        w(f"  \\draw[bar] ({x-CAP:.2f},{ymm(v):.2f}) -- ({x+CAP:.2f},{ymm(v):.2f});")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="full")
    a = ap.parse_args(argv)

    src = ROOT / "results" / "crossed_auxiliary_v1" / a.stage / "summary.json"
    report = json.loads(src.read_text(encoding="utf8"))
    if not report["audit"]["clean"]:
        raise SystemExit(f"refusing to plot an unclean audit: {src}")
    fam, est = report["families"], report["estimates"]

    order = families_in(report)
    X_FAM, X_MEAN, X_B_END = panel_b_geometry(len(order))
    g = {f: fam[f]["gains"] for f in order}
    arm = {k: ci95([g[f][k] for f in order]) for k in ("MM", "MP", "PM", "PP")}
    inter = {f: (g[f]["MM"] - g[f]["MP"]) - (g[f]["PM"] - g[f]["PP"]) for f in order}
    ix = ci95([inter[f] for f in order])
    check("MM", arm["MM"], est["measured_gain"])
    check("PP", arm["PP"], est["permuted_gain"])
    check("interaction", ix, est["interaction"])
    fit_gap = {"M": est["fit_measured_response"]["mean"],    # MM - PM
               "P": est["fit_permuted_response"]["mean"]}    # MP - PP
    check_gap = {"M": arm["MM"][0] - arm["PM"][0], "P": arm["MP"][0] - arm["PP"][0]}
    for c in "MP":
        if abs(fit_gap[c] - check_gap[c]) > 1e-9:
            raise SystemExit(f"fit gap {c} disagrees with summary")

    L = []
    w = L.append
    w("% Generated by scripts/make_crossed_figure.py; do not edit.")
    w(r"\begin{tikzpicture}[x=1mm,y=1mm,")
    w(r"    ax/.style={black!60,line width=0.3pt},")
    w(r"    zero/.style={black!45,line width=0.3pt,dotted},")
    w(r"    bar/.style={black,line width=0.5pt},")
    w(r"    fitM/.style={black,line width=0.8pt},")
    w(r"    fitP/.style={black,line width=0.8pt,dash pattern=on 2.2pt off 1.4pt},")
    w(r"    meanM/.style={fill=black,draw=black,line width=0.5pt},")
    w(r"    meanP/.style={fill=white,draw=black,line width=0.6pt},")
    w(r"    fam/.style={fill=black!40,draw=white,line width=0.2pt}]")

    # ---- panel (a) -------------------------------------------------------
    w(r"  %% panel (a): Recall@10 gain by fitting x conditioning")
    y_axis(w, 0.0, r"Recall@10 gain (pp)")
    w(f"  \\draw[zero] (0,{ymm(0):.2f}) -- ({X_A_END:.1f},{ymm(0):.2f});")
    w(f"  \\draw[ax] (0,{ymm(Y_LO):.2f}) -- ({X_A_END:.1f},{ymm(Y_LO):.2f});")
    for c, name, pair in (("M", "measured", "MM-PM"), ("P", "permuted", "MP-PP")):
        x = X_COND[c]
        w(f"  \\draw[ax] ({x:.1f},{ymm(Y_LO):.2f}) -- ({x:.1f},{ymm(Y_LO)-1.2:.2f});")
        w(f"  \\node[anchor=north,font=\\small,inner sep=0pt] at ({x:.1f},{ymm(Y_LO)-2.0:.2f}) "
          f"{{{name}}};")
        w(f"  \\node[anchor=north,font=\\small,inner sep=0pt] at ({x:.1f},{ymm(Y_LO)-6.5:.2f}) "
          f"{{${pair.replace('-', '{-}')}={fit_gap[c]:+.2f}$}};")
    w(f"  \\node[anchor=north,font=\\small,inner sep=0pt] at ({X_A_END/2:.1f},{ymm(Y_LO)-11.5:.2f}) "
      f"{{conditioning responses}};")

    # family dots: drawn first so means and intervals sit on top
    for fit in "MP":
        for c in "MP":
            x = X_COND[c] + FIT_DX[fit] + (FAM_DX if fit == "P" else -FAM_DX)
            for f in order:
                w(f"  \\fill[fam] ({x:.2f},{ymm(g[f][fit + c]):.2f}) circle ({FAM_R}mm);")
    # mean lines connect each fitting type across conditioning types
    for fit in "MP":
        xs = [X_COND[c] + FIT_DX[fit] for c in "MP"]
        ys = [arm[fit + c][0] for c in "MP"]
        w(f"  \\draw[fit{fit}] ({xs[0]:.2f},{ymm(ys[0]):.2f}) -- ({xs[1]:.2f},{ymm(ys[1]):.2f});")
    for fit in "MP":
        for c in "MP":
            x = X_COND[c] + FIT_DX[fit]
            m, lo, hi = arm[fit + c]
            interval(w, x, lo, hi)
            w(f"  \\filldraw[mean{fit}] ({x:.2f},{ymm(m):.2f}) circle ({MEAN_R}mm);")

    # legend in the empty upper right of panel (a)
    lx, ly = 25.0, ymm(22.0)
    for i, (fit, text) in enumerate((("M", "fit on measured"), ("P", "fit on permuted"))):
        yy = ly - 4.6 * i
        w(f"  \\draw[fit{fit}] ({lx:.1f},{yy:.2f}) -- ({lx+7:.1f},{yy:.2f});")
        w(f"  \\filldraw[mean{fit}] ({lx+3.5:.1f},{yy:.2f}) circle ({MEAN_R}mm);")
        w(f"  \\node[anchor=west,font=\\small,inner sep=0pt] at ({lx+8.5:.1f},{yy:.2f}) {{{text}}};")
    yy = ly - 9.2
    w(f"  \\fill[fam] ({lx+3.5:.1f},{yy:.2f}) circle ({FAM_R}mm);")
    w(f"  \\node[anchor=west,font=\\small,inner sep=0pt] at ({lx+8.5:.1f},{yy:.2f}) {{one family}};")
    w(f"  \\node[font=\\small] at ({X_A_END/2:.1f},{ymm(Y_LO)-18.5:.2f}) {{(a)}};")

    # ---- panel (b) -------------------------------------------------------
    w(r"  %% panel (b): per-family interaction")
    y_axis(w, XB, r"$\Delta_{\mathrm{FC}}$ (pp)")
    w(f"  \\draw[zero] ({XB:.1f},{ymm(0):.2f}) -- ({XB+X_B_END:.1f},{ymm(0):.2f});")
    w(f"  \\draw[ax] ({XB:.1f},{ymm(Y_LO):.2f}) -- ({XB+X_B_END:.1f},{ymm(Y_LO):.2f});")
    for f, x in zip(order, X_FAM, strict=True):
        w(f"  \\fill[fam] ({XB+x:.1f},{ymm(inter[f]):.2f}) circle ({MEAN_R}mm);")
        w(f"  \\node[rotate=90,anchor=east,font=\\small,inner sep=0pt] "
          f"at ({XB+x:.1f},{ymm(Y_LO)-1.5:.2f}) {{{LABEL.get(f, f.upper())}}};")
    xm = XB + X_MEAN
    w(f"  \\draw[ax,densely dotted] ({xm-4.0:.1f},{ymm(Y_LO):.2f}) -- ({xm-4.0:.1f},{ymm(Y_HI):.2f});")
    interval(w, xm, ix[1], ix[2])
    w(f"  \\filldraw[meanM] ({xm:.1f},{ymm(ix[0]):.2f}) circle ({MEAN_R}mm);")
    w(f"  \\node[anchor=west,font=\\small,inner sep=0pt] at ({xm+1.8:.1f},{ymm(ix[0]):.2f}) "
      f"{{${ix[0]:+.2f}$}};")
    w(f"  \\node[rotate=90,anchor=east,font=\\small,inner sep=0pt] "
      f"at ({xm:.1f},{ymm(Y_LO)-1.5:.2f}) {{mean}};")
    w(f"  \\node[font=\\small] at ({XB+X_B_END/2:.1f},{ymm(Y_LO)-18.5:.2f}) {{(b)}};")
    w(r"\end{tikzpicture}")

    out = ROOT / "report" / "generated" / "fig_crossed_interaction.tex"
    out.write_text("\n".join(L) + "\n", encoding="utf8")
    print(f"wrote {out.relative_to(ROOT)}")
    for k, (m, lo, hi) in arm.items():
        print(f"  {k} gain {m:+.2f} [{lo:+.2f},{hi:+.2f}]")
    print(f"  fitting effect: measured cond {fit_gap['M']:+.2f}, "
          f"permuted cond {fit_gap['P']:+.2f}")
    print(f"  interaction per family: "
          + ", ".join(f"{f.upper()} {inter[f]:+.2f}" for f in order))
    print(f"  interaction mean {ix[0]:+.2f} [{ix[1]:+.2f},{ix[2]:+.2f}] (positive in "
          f"{sum(v > 0 for v in inter.values())}/{len(order)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
