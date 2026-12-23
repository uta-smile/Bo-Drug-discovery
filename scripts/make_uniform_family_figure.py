r"""Emit the uniform-history per-family Recall@10 gain figure from the artefacts.

    python scripts/make_uniform_family_figure.py

Supplement S1.3 carried this figure as a stored PDF with no generator anywhere
in the repository: nothing tied it to the artefacts, and nothing would have
redrawn it when the family set changed. This script replaces that PDF.

**What it draws.** One group of bars per protein family, under uniformly
sampled auxiliary histories: the Recall@10 gain over single-task BO of the
fitted multi-task GP and of the fully pooled GP, in percentage points. Each bar
averages that family's two budget-specific contrasts, which is what the
supplement caption claims and what the design-cell table tabulates.

**Why a .tex and not a .pdf.** Every other generated figure and table in this
report is pulled in with \input as TikZ (fig_crossed_interaction.tex,
table_crossed.tex, table_decomp_families.tex and the rest); the retired PDF was
the only \includegraphics from generated/. TikZ sets the labels in the
document's own font, diffs in review, and needs no image toolchain in
report/build.sh, which checks only that \includegraphics targets exist. For
this file to be used, the supplement's \includegraphics line must become
\input{generated/fig_uniform_family_recall} -- a manuscript edit this script
does not make.

**Which families.** Read off results/winleak_*_b*.json, never a list typed
here, and keyed by name throughout. FAMILY_ORDER fixes the left-to-right order
of the families it names, so adding one appends a group rather than reshuffling
the figure; anything it does not name follows, sorted. The bar geometry and the
y range are computed from the data, so a seventh family gets a seventh group
and an axis that still contains it.

**Cross-check.** Every bar is compared against the matching family-level vector
in results/family_inference_audit.json when that file is present, the way
make_crossed_figure.py checks itself against the crossed summary. The pairing
is by name, not by position. A figure that disagrees with the audit means one
of the two is wrong, so this refuses to write rather than drawing it.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
AUDIT = RESULTS / "family_inference_audit.json"
OUT = ROOT / "report" / "generated" / "fig_uniform_family_recall.tex"

# Display order, never the list of families; see the module docstring.
# Matches the row order of Table~\ref{tab:families}, so the seventh family is
# placed by the same rule as the other six rather than falling to the sorted
# tail.  An eighth still appends rather than reshuffling these.
FAMILY_ORDER = ("cathepsin", "cyp", "dpp", "hdac", "jak", "mmp", "pi3k")
LABEL = {"pi3k": "PI3K"}
# arm -> (legend text, TikZ style, the audit record that must agree with it)
SERIES = (("mt", "Fitted multi-task GP", "barMt", "MtUniform"),
          ("pooled", "Fully pooled GP", "barPooled", "PooledUniform"))
UNIFORM = "winleak_{family}_b{budget}.json"

# Geometry in mm. Only the per-bar sizes are fixed here; everything that
# depends on how many families there are is computed from the family count.
BAR_W = 3.2          # one bar
BAR_GAP = 0.5        # between the two bars of one family
GROUP_PAD = 4.0      # blank space between families
Y_MM = 45.0          # millimetres spanned by the whole y range
TICK_STEP = 5.0      # percentage points between y ticks
LEFT_PAD = 5.0       # from the y axis to the first bar


def family_label(family: str) -> str:
    """Display name for a family, upper-cased when LABEL has no entry."""
    return LABEL.get(family, family.upper())


def discover(results: Path = RESULTS) -> dict[str, list[int]]:
    """Families and their budgets, from the uniform-history artefact names.

    A family needs at least two budget cells: a bar is defined as the mean over
    that family's budgets, so a one-budget family would quietly be a different
    quantity from the bars beside it.
    """
    pattern = re.compile(r"winleak_(.+)_b(\d+)\.json")
    cells: dict[str, list[int]] = defaultdict(list)
    for path in sorted(results.glob("winleak_*_b*.json")):
        match = pattern.fullmatch(path.name)
        if match:
            cells[match.group(1)].append(int(match.group(2)))
    thin = sorted(f for f, b in cells.items() if len(b) < 2)
    if thin:
        raise SystemExit(
            f"{results} holds a single uniform-history budget for "
            f"{', '.join(thin)}; each bar is the mean over a family's budget "
            "cells, so a one-budget family is not the quantity the others are")
    if not cells:
        raise SystemExit(f"{results} holds no winleak_<family>_b<budget>.json")
    return {f: sorted(b) for f, b in cells.items()}


def ordered(families) -> list[str]:
    """The families present: those FAMILY_ORDER names first, then the rest."""
    present = set(families)
    named = [f for f in FAMILY_ORDER if f in present]
    return named + sorted(present.difference(named))


def gain(path: Path, arm: str) -> float:
    """Mean Recall@10 gain of ``arm`` over ``stl`` in one cell, in points."""
    cell = json.loads(path.read_text(encoding="utf-8"))
    a = np.asarray(cell["arms"][arm]["recall"], float)
    s = np.asarray(cell["arms"]["stl"]["recall"], float)
    if a.shape != s.shape or not len(a):
        raise SystemExit(f"{path}: unpaired {arm}/stl campaigns")
    return float((a - s).mean() * 100.0)


def family_gains(cells: dict[str, list[int]],
                 results: Path = RESULTS) -> dict[str, dict[str, float]]:
    """Per family and arm, the mean over that family's budget cells."""
    out: dict[str, dict[str, float]] = {}
    for family, budgets in cells.items():
        paths = [results / UNIFORM.format(family=family, budget=b)
                 for b in budgets]
        out[family] = {arm: float(np.mean([gain(p, arm) for p in paths]))
                       for arm, _, _, _ in SERIES}
    return out


def check_against_audit(order, gains, audit_path: Path = AUDIT) -> str:
    """Compare every bar against the audit's own family-level vector.

    The audit stores each vector in its own family order, so the comparison
    pairs by name. Zipping two independently ordered family sequences is
    exactly how a figure ends up printing one family's number under another
    family's label, and it raises nothing when it does.
    """
    if not audit_path.exists():
        return f"not checked against the audit: {audit_path.name} is absent"
    records = {r["name"]: r for r in json.loads(
        audit_path.read_text(encoding="utf-8"))["records"]}
    checked = 0
    for arm, _, _, record in SERIES:
        rec = records.get(record)
        if rec is None:
            raise SystemExit(f"{audit_path.name} holds no {record} record")
        if rec["n"] != len(order):
            raise SystemExit(
                f"{record}: the audit spans {rec['n']} families and this "
                f"figure has {len(order)}; they are reading different artefacts")
        for family, value in zip(sorted(order), rec["values"], strict=True):
            if abs(gains[family][arm] - value) > 1e-9:
                raise SystemExit(
                    f"{record}/{family}: figure {gains[family][arm]:+.4f} "
                    f"disagrees with the audit {value:+.4f}")
            checked += 1
    return f"{checked} bars agree with {audit_path.name}"


def bounds(values) -> tuple[float, float, list[float]]:
    """A y range on round ticks that contains every bar and zero."""
    lo = TICK_STEP * np.floor(min(0.0, min(values)) / TICK_STEP)
    hi = TICK_STEP * np.ceil(max(0.0, max(values)) / TICK_STEP)
    ticks = np.arange(lo, hi + TICK_STEP / 2.0, TICK_STEP)
    return float(lo), float(hi), [float(t) for t in ticks]


def fmt_tick(value: float) -> str:
    """Zero sets bare; every other tick keeps its sign."""
    return "$0$" if value == 0 else f"${value:+.0f}$"


def render(order, gains) -> list[str]:
    """The TikZ body, with every length derived from the family count."""
    flat = [gains[f][arm] for f in order for arm, _, _, _ in SERIES]
    y_lo, y_hi, ticks = bounds(flat)
    span = y_hi - y_lo

    def ymm(value: float) -> float:
        return (value - y_lo) * Y_MM / span

    group_w = len(SERIES) * BAR_W + BAR_GAP * (len(SERIES) - 1)
    step = group_w + GROUP_PAD
    x_end = LEFT_PAD + step * len(order) - GROUP_PAD + LEFT_PAD

    out: list[str] = []
    w = out.append
    w("% Generated by scripts/make_uniform_family_figure.py; do not edit.")
    w(r"\begin{tikzpicture}[x=1mm,y=1mm,")
    w(r"    ax/.style={black!60,line width=0.3pt},")
    w(r"    zero/.style={black!45,line width=0.3pt,dotted},")
    w(r"    barMt/.style={fill=black!70,draw=black,line width=0.3pt},")
    w(r"    barPooled/.style={fill=black!20,draw=black,line width=0.3pt}]")

    w(f"  \\draw[ax] (0,{ymm(y_lo):.2f}) -- (0,{ymm(y_hi):.2f});")
    for tick in ticks:
        w(f"  \\draw[ax] (0,{ymm(tick):.2f}) -- (-1.2,{ymm(tick):.2f});")
        w(f"  \\node[anchor=east,font=\\small,inner sep=0.6mm] at "
          f"(-1.2,{ymm(tick):.2f}) {{{fmt_tick(tick)}}};")
    w(f"  \\node[rotate=90,font=\\small] at "
      f"(-12.5,{ymm((y_lo + y_hi) / 2.0):.2f}) "
      r"{Recall@10 change (percentage points)};")
    w(f"  \\draw[zero] (0,{ymm(0.0):.2f}) -- ({x_end:.1f},{ymm(0.0):.2f});")

    for i, family in enumerate(order):
        x0 = LEFT_PAD + step * i
        for j, (arm, _, style, _) in enumerate(SERIES):
            left = x0 + j * (BAR_W + BAR_GAP)
            w(f"  \\filldraw[{style}] ({left:.2f},{ymm(0.0):.2f}) rectangle "
              f"({left + BAR_W:.2f},{ymm(gains[family][arm]):.2f});")
        # Rotated, as panel (b) of make_crossed_figure.py sets its family
        # names. Horizontal labels fit only while every family name is short:
        # at six they do, and CATHEPSIN then overprints PI3K without any
        # warning, because TikZ places overlapping nodes happily.
        w(f"  \\node[rotate=90,anchor=east,font=\\small,inner sep=0.8mm] at "
          f"({x0 + group_w / 2.0:.2f},{ymm(y_lo) - 1.0:.2f}) "
          f"{{{family_label(family)}}};")

    lx, ly = LEFT_PAD, ymm(y_hi) + 4.0
    for j, (_, text, style, _) in enumerate(SERIES):
        yy = ly - 4.4 * j
        w(f"  \\filldraw[{style}] ({lx:.1f},{yy - 1.1:.2f}) rectangle "
          f"({lx + 3.2:.1f},{yy + 1.1:.2f});")
        w(f"  \\node[anchor=west,font=\\small,inner sep=0pt] at "
          f"({lx + 4.7:.1f},{yy:.2f}) {{{text}}};")
    w(r"\end{tikzpicture}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--audit", type=Path, default=AUDIT)
    args = ap.parse_args(argv)

    cells = discover(args.results)
    order = ordered(cells)
    gains = family_gains(cells, args.results)
    note = check_against_audit(order, gains, args.audit)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(render(order, gains)) + "\n",
                        encoding="utf-8")
    print(f"wrote {args.out} ({len(order)} families: {', '.join(order)})")
    print(f"  {note}")
    for family in order:
        budgets = "+".join(str(b) for b in cells[family])
        bars = "  ".join(f"{arm} {gains[family][arm]:+7.2f}"
                         for arm, _, _, _ in SERIES)
        print(f"  {family_label(family):<10} b{budgets:<10} {bars}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
