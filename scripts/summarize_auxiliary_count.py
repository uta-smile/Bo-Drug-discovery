"""Read the auxiliary-count sweep and answer the questions it pre-registered.

    python scripts/summarize_auxiliary_count.py
    python scripts/summarize_auxiliary_count.py --emit-tex

The tests here are the ones written into
``scripts/auxiliary_count_sweep.py`` before any cell had run, and they are
evaluated in that order so the answer cannot be chosen after the fact. Nothing
in this file decides what counts as support; it only reports which branch the
numbers fell into.

The statistical unit is the protein family. With n families the two-sided
signed-rank floor is ``2/2**n``, so a unanimous sign saturates the test and the
p reports unanimity rather than magnitude. Effects and intervals are therefore
the evidence, and every p is rendered at its floor's own precision so that a
value sitting on the floor cannot be mistaken for one merely near it.

PRE-REGISTRATION OF THE SEVENTH FAMILY. Written 2026-12-22, before any jak
cell had run. Going from six families to seven recomputes every p rather than
lowering the floor the same p is compared against: the signed-rank statistic
is taken over a different set of units, so a p can rise as easily as fall.
What follows is the expectation recorded in advance, so that whichever way jak
falls, it cannot afterwards be presented as the one that was anticipated.

Each family holds four targets, hence three auxiliaries per primary, so the
k=3 cell exercises the complete auxiliary set. g(3) is therefore a
re-measurement of the crossed experiment's measured arm under fresh history
draws, not an independent estimate of it. Across the six families already run,
g(3) sits 0.91 points below that arm's per-family total on average, spread
0.96, five of six below. jak's crossed total is 6.37.

Expected:

* jak g(3) near +5.5, within +4 to +7.
* jak g(1) positive, near +2.5, from the g(1)/g(3) ratio of 0.5 to 0.7 holding
  in the five families whose gain is clearly positive.
* jak g(3) - g(1) positive, near +3, so that contrast goes 6/6 to 7/7 and its
  p moves from 0.03125 to 0.015625.
* g(1) stays short of unanimity because cathepsin is -0.10, so it goes 5/6 to
  6/7 and its p does not reach the floor.
* The most-minus-least separation and the one-to-three difference each move by
  less than one point.

Surprising, and in that event the finding rather than a footnote:

* jak g(3) - g(1) negative. Unanimity breaks, the count effect loses the floor,
  and a claim that auxiliaries help by accumulating would rest on six families
  that the seventh contradicts.
* jak g(3) outside +2 to +9, which would mean the sweep is not measuring what
  the crossed arm measures; no seven-family number should be quoted until that
  is explained.
* jak g(1) above +5, leaving little room between one auxiliary and three and
  placing jak's transfer in a single assay.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from decimal import Decimal
import numpy as np
from scipy.stats import t, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUXCOUNT_OUT")
            or (ROOT / "results" / "auxiliary_count_v1"))
GEN = ROOT / "report" / "generated"
OUT_JSON = ROOT / "results" / "auxiliary_count.json"
# Fixed in the sweep's docstring before any cell ran.
FALSIFY_POINTS = 2.0


# A floor of 2/2**n has n-1 decimals, so twenty covers every unit in this
# study. The guard keeps a non-dyadic value that reaches exact() by accident
# from printing fifty digits of a double's binary expansion. Choosing a fixed
# width instead would truncate anything deeper without saying so, which is the
# same defect one unit further down. Shared with
# scripts/revision_controls_tables.py and scripts/family_inference_audit.py.
EXACT_MAX_DECIMALS = 20


def exact(p: float) -> str:
    text = format(Decimal(p).normalize(), "f")
    frac = text.split(".")[1] if "." in text else ""
    return text if len(frac) <= EXACT_MAX_DECIMALS else f"{p:.3f}"


def render_p(p: float, floor: float) -> str:
    return exact(p) if p <= floor * (1.0 + 1e-9) else f"{p:.3f}"


def stat(values: np.ndarray, name: str) -> dict:
    """Mean, t interval, exact two-sided signed-rank p, sign count."""
    v = np.asarray(values, float)
    n = len(v)
    mean = float(v.mean())
    floor = 2.0 ** (1 - n)
    if np.allclose(v, 0.0):
        return {"name": name, "n": n, "estimate": mean, "ci95": [0.0, 0.0],
                "p": 1.0, "p_floor": floor, "positive": 0}
    half = float(t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n))
    p = float(wilcoxon(v, alternative="two-sided", method="auto").pvalue)
    return {"name": name, "n": n, "estimate": mean,
            "ci95": [mean - half, mean + half], "p": p, "p_floor": floor,
            "positive": int((v > 0).sum())}


def load_cells(stage: str) -> dict[str, list[dict]]:
    root = BASE / stage
    if not root.is_dir():
        raise SystemExit(f"{root} is missing; run the sweep first")
    out: dict[str, list[dict]] = {}
    for fam_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        docs = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(fam_dir.glob("*.json"))]
        if docs:
            out[fam_dir.name] = docs
    if not out:
        raise SystemExit(f"{root} holds no cells")
    require_complete(out)
    return out


def require_complete(cells: dict[str, list[dict]]) -> None:
    """Refuse a family whose grid has holes, and an uneven repeat count.

    Running on fewer families is legitimate and the count is declared in
    ``\auxFamilies``. Running on part of a family is not: the family is the
    statistical unit, and a half-written directory would enter the signed
    rank test as a unit measured over a different design from its peers,
    with nothing in the output saying so. That is the live case rather than
    a hypothetical one, because this script is a stage of
    ``scripts/regenerate_report.py``: a rebuild launched while the sweep is
    mid-flight would otherwise average whatever cells had reached disk and
    report the result as though the sweep had finished.
    """
    repeats = {}
    for family, docs in sorted(cells.items()):
        grid = {(int(d["target_index"]), int(d["repeat"])) for d in docs}
        targets = sorted({i for i, _ in grid})
        runs = sorted({r for _, r in grid})
        want = {(i, r) for i in range(max(targets) + 1)
                for r in range(max(runs) + 1)}
        missing = want - grid
        if missing or targets != list(range(len(targets))):
            raise SystemExit(
                f"{family} holds {len(grid)} of {len(want)} cells: the sweep "
                f"has not finished for it, or a worker died. Missing "
                f"{len(missing)} (target, repeat) pairs, first few "
                f"{sorted(missing)[:5]}. A family is the statistical unit "
                "and a partial one cannot stand beside a complete one")
        repeats[family] = (len(targets), max(runs) + 1)
    # A family holding one complete target passes the rectangle check on its
    # own, so the shape is compared across families as well as within one.
    for axis, which in ((0, "target counts"), (1, "repeat counts")):
        seen = {f: n[axis] for f, n in repeats.items()}
        if len(set(seen.values())) > 1:
            raise SystemExit(
                f"families were run with different {which}, so they carry "
                "unequal weight in a test that treats each as one unit: "
                + ", ".join(f"{f}={n}" for f, n in sorted(seen.items())))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="full", choices=["full", "total"])
    ap.add_argument("--emit-tex", action="store_true")
    a = ap.parse_args()
    cells = load_cells(a.stage)
    families = sorted(cells)

    # --- the internal control, before any result is read ------------------
    drift = max(float(d["stl_invariance_max_drift"])
                for docs in cells.values() for d in docs)
    if drift != 0.0:
        raise SystemExit(
            f"stl moved by {drift} when only the auxiliary subset changed; "
            "the baseline is not value-free and no gain below is a gain")
    n_cells = sum(len(v) for v in cells.values())
    print(f"{n_cells} cells over {len(families)} families: "
          + ", ".join(f"{f}({len(cells[f])})" for f in families))
    print(f"stl invariance across every auxiliary subset: max drift {drift}")

    # --- gains by auxiliary count ------------------------------------------
    # One value per family per k: the mean over its targets, repeats, budgets
    # and over every subset of that size, so no subset is preferred.
    by_fam: dict[str, dict[int, float]] = {}
    strat: dict[str, dict[str, float]] = {}
    for fam in families:
        per_k: dict[int, list[float]] = {1: [], 2: [], 3: []}
        most: list[float] = []
        least: list[float] = []
        for d in cells[fam]:
            budgets = [str(b) for b in d["budgets"]]
            singles: list[tuple[float, float]] = []
            for cell in d["subsets"].values():
                g = float(np.mean([
                    (cell["mt"]["recall"][b] - d["stl"]["recall"][b]) * 100.0
                    for b in budgets]))
                per_k[cell["n_auxiliary"]].append(g)
                if cell["n_auxiliary"] == 1:
                    rho = cell["coupling"][0]
                    if rho is not None:
                        singles.append((float(rho), g))
            if len(singles) == 3:
                singles.sort()
                least.append(singles[0][1])
                most.append(singles[-1][1])
        by_fam[fam] = {k: float(np.mean(v)) for k, v in per_k.items()}
        strat[fam] = {"most_coupled": float(np.mean(most)),
                      "least_coupled": float(np.mean(least))}

    g = {k: stat(np.array([by_fam[f][k] for f in families]), f"g{k}")
         for k in (1, 2, 3)}
    print(f"\n{'auxiliaries':<14}{'gain':>9}{'95% CI':>22}{'p':>12}{'sign':>7}")
    for k in (1, 2, 3):
        s = g[k]
        lo, hi = s["ci95"]
        ci = f"[{lo:+.2f},{hi:+.2f}]"
        sign = f"{s['positive']}/{s['n']}"
        print(f"  k = {k:<10}{s['estimate']:>+9.2f}{ci:>22}"
              f"{render_p(s['p'], s['p_floor']):>14}{sign:>8}")

    # --- the pre-registered tests, in the order they were written ----------
    d31 = stat(np.array([by_fam[f][3] - by_fam[f][1] for f in families]),
               "g3_minus_g1")
    d21 = stat(np.array([by_fam[f][2] - by_fam[f][1] for f in families]),
               "g2_minus_g1")
    d32 = stat(np.array([by_fam[f][3] - by_fam[f][2] for f in families]),
               "g3_minus_g2")
    spans_zero = d31["ci95"][0] <= 0.0 <= d31["ci95"][1]
    falsified = bool(spans_zero and d31["estimate"] < FALSIFY_POINTS)
    print("\nPRE-REGISTERED TEST -- does the gain grow with the count?")
    print(f"  g(3) - g(1) = {d31['estimate']:+.2f} "
          f"[{d31['ci95'][0]:+.2f},{d31['ci95'][1]:+.2f}], "
          f"p = {render_p(d31['p'], d31['p_floor'])}, "
          f"{d31['positive']}/{d31['n']} families positive")
    print(f"  interval contains zero: {spans_zero}; "
          f"point estimate below {FALSIFY_POINTS:.1f} points: "
          f"{d31['estimate'] < FALSIFY_POINTS}")
    print("  VERDICT: the transfer reading is "
          + ("CONTRADICTED by this test" if falsified
             else "NOT contradicted by this test"))
    saturates = bool(not (d32["ci95"][0] <= 0.0 <= d32["ci95"][1]) is False
                     and False)  # placeholder, replaced below
    first_moves = not (d21["ci95"][0] <= 0.0 <= d21["ci95"][1])
    second_moves = not (d32["ci95"][0] <= 0.0 <= d32["ci95"][1])
    saturates = bool(first_moves and not second_moves)
    print("\nSATURATION")
    print(f"  g(2) - g(1) = {d21['estimate']:+.2f} "
          f"[{d21['ci95'][0]:+.2f},{d21['ci95'][1]:+.2f}] "
          f"excludes zero: {first_moves}")
    print(f"  g(3) - g(2) = {d32['estimate']:+.2f} "
          f"[{d32['ci95'][0]:+.2f},{d32['ci95'][1]:+.2f}] "
          f"excludes zero: {second_moves}")
    print(f"  saturates at two auxiliaries: {saturates}")

    # --- the reconciliation, both branches written in advance --------------
    most = stat(np.array([strat[f]["most_coupled"] for f in families]), "most")
    least = stat(np.array([strat[f]["least_coupled"] for f in families]),
                 "least")
    share_most = (100.0 * most["estimate"] / g[3]["estimate"]
                  if g[3]["estimate"] != 0 else float("nan"))
    share_least = (100.0 * least["estimate"] / g[3]["estimate"]
                   if g[3]["estimate"] != 0 else float("nan"))
    # Neither arm is printed as a percentage of g(3). The quotient of two
    # point estimates invites being read as a decomposition of the gain, and
    # the least-coupled interval includes zero, so its denominator is not
    # known to be nonzero and the quotient has no usable interval of its own.
    # A number printed here is a number that gets copied into prose.
    print("\nRECONCILIATION WITH THE RELATEDNESS SLOPE (k = 1, by coupling)")
    for label, s in (("most-coupled single auxiliary ", most),
                     ("least-coupled single auxiliary", least)):
        clears = "clears zero" if not (
            s["ci95"][0] <= 0.0 <= s["ci95"][1]) else "includes zero"
        print(f"  {label} {s['estimate']:+.2f} "
              f"[{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]  {clears}")
    gap = stat(np.array([strat[f]["most_coupled"] - strat[f]["least_coupled"]
                         for f in families]), "most_minus_least")
    quality_separates = not (gap["ci95"][0] <= 0.0 <= gap["ci95"][1])
    print(f"  most - least = {gap['estimate']:+.2f} "
          f"[{gap['ci95'][0]:+.2f},{gap['ci95'][1]:+.2f}], "
          f"separates: {quality_separates}")
    branch = ("(i) quality dominates count; the relatedness slope stands"
              if quality_separates else
              "(ii) insensitive to relatedness as well as to count; "
              "this collides with the slope rather than explaining it")
    print(f"  BRANCH: {branch}")

    print(f"\n{'family':<11}{'g(1)':>9}{'g(2)':>9}{'g(3)':>9}"
          f"{'most':>9}{'least':>9}")
    for f in families:
        print(f"  {f:<9}{by_fam[f][1]:>+9.2f}{by_fam[f][2]:>+9.2f}"
              f"{by_fam[f][3]:>+9.2f}{strat[f]['most_coupled']:>+9.2f}"
              f"{strat[f]['least_coupled']:>+9.2f}")

    payload = {"stage": a.stage, "families": families, "n_cells": n_cells,
               "stl_invariance_max_drift": drift,
               "falsification_threshold_points": FALSIFY_POINTS,
               "gain_by_count": {str(k): g[k] for k in (1, 2, 3)},
               "per_family": {f: {"gain_by_count": by_fam[f],
                                  "by_coupling": strat[f]}
                              for f in families},
               "g3_minus_g1": d31, "g2_minus_g1": d21, "g3_minus_g2": d32,
               "transfer_reading_contradicted": falsified,
               "saturates_at_two": saturates,
               "most_minus_least": gap,
               "quality_separates": quality_separates,
               "most_coupled": most, "least_coupled": least,
               # Kept as a record of what was computed, not as a result.
               # Both are ratios of two noisy estimates and the denominator
               # of neither is known to be nonzero; they are not quotable and
               # deliberately reach no macro.
               "share_of_g3_not_quotable": {
                   "most_coupled_pct": share_most,
                   "least_coupled_pct": share_least,
                   "why": "ratio of two point estimates, least-coupled "
                          "interval includes zero"}}
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT_JSON.relative_to(ROOT)}")

    if a.emit_tex:
        lines = ["% Generated by scripts/summarize_auxiliary_count.py; "
                 "do not edit."]

        def mac(name: str, value: str) -> None:
            lines.append(f"\\newcommand{{\\aux{name}}}{{{value}}}")

        for k in (1, 2, 3):
            s = g[k]
            w = {1: "One", 2: "Two", 3: "Three"}[k]
            mac(f"Gain{w}", f"${s['estimate']:+.2f}$")
            mac(f"Gain{w}Ci",
                f"$[{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]$")
            mac(f"Gain{w}P", render_p(s["p"], s["p_floor"]))
            mac(f"Gain{w}Positive", f"{s['positive']}/{s['n']}")
        for nm, s in (("ThreeMinusOne", d31), ("TwoMinusOne", d21),
                      ("ThreeMinusTwo", d32), ("MostMinusLeast", gap)):
            mac(nm, f"${s['estimate']:+.2f}$")
            mac(nm + "Ci", f"$[{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]$")
            mac(nm + "P", render_p(s["p"], s["p_floor"]))
        # No share macro for either arm. A share is one noisy point estimate
        # over another, and the least-coupled interval includes zero, so the
        # ratio's own interval runs to infinity. The contrast and its interval
        # say what the share was reaching for and can be read against zero.
        for nm, s in (("MostCoupled", most), ("LeastCoupled", least)):
            mac(nm, f"${s['estimate']:+.2f}$")
            mac(nm + "Ci", f"$[{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]$")
            mac(nm + "P", render_p(s["p"], s["p_floor"]))
        mac("Families", str(len(families)))
        mac("Cells", str(n_cells))
        mac("Subsets", "7")
        mac("PFloor", exact(2.0 ** (1 - len(families))))
        mac("FalsifyPoints", f"${FALSIFY_POINTS:.1f}$")
        (GEN / "macros_auxcount.tex").write_text("\n".join(lines) + "\n",
                                                 encoding="utf-8")
        print(f"wrote {(GEN / 'macros_auxcount.tex').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
