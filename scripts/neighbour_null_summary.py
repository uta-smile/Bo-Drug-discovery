"""Read the neighbourhood-permutation sweep and report what it can support.

    uv run --locked python scripts/neighbour_null_summary.py

THE QUESTION. C1 permutes each auxiliary column across the whole library and
watches the multi-task gain collapse. That says compound-level pairing matters.
It does not say the auxiliary assay carries information *about that compound*,
because a whole-library permutation destroys chemistry-level information at the
same time: if a compound's auxiliary value were simply predictable from its
chemical neighbours, the auxiliary would be a chemistry readout rather than a
biological signal, and C1 would look exactly the same.

The neighbourhood null permutes each auxiliary column only among chemically
similar compounds, so chemistry-level information survives and compound-level
identity does not. The quantity reported here is the **retained fraction** of
the pairing effect,

    retained = (gain_neighbour - gain_global) / (gain_real - gain_global)

on one (family, budget) cell: 1.0 means a chemical neighbour's auxiliary value
served just as well, so nothing compound-specific was being used; 0.0 means the
gain needs the right compound and collapses as hard as under a whole-library
permutation. Signs are not clipped -- a value outside [0, 1] is sampling noise
or a real overshoot, and hiding it would be the wrong kind of tidy.

WHY EVERY NUMBER CARRIES THREE DIAGNOSTICS. At a tight radius most compounds
are alone in their neighbourhood and cannot be permuted at all. The null is
then the identity, the retained fraction is 1.0 by construction, and it means
nothing. So the singleton fraction, the fraction of history values that moved,
and the achieved Spearman correlation against the true column are printed
beside every estimate and stored beside every number. A retained fraction near
1 at a radius where little moved is not evidence of chemistry-level
information; it is evidence that no test was run.

NOTE ON UNITS. The primary statistics in this output are differences of
measured Recall@10 gains, in points, with their own intervals. The retained
fraction below divides one noisy estimate by another; it is a reading aid for
the shape of the curve and carries no inference. Do not quote it as a share.

THE CONFOUND THAT GATES THE WHOLE EXPERIMENT, AND ITS CONTROL. The moved
fraction is not a free parameter of the neighbourhood null: it falls as the
radius tightens, because more compounds end up alone in their neighbourhood.
So "retention rises with radius" and "less of the column was permuted at a
tighter radius" are the same observation stated twice, and the radius curve on
its own cannot say which is responsible. The rate-matched control
(``experiments/12_rate_matched_control.sh``) removes it: the same fraction of
values is permuted, with replacements drawn uniformly at random instead of
from a chemical neighbourhood. If the neighbourhood null retains substantially
more than the rate-matched control at the same moved fraction, chemical
similarity is doing the work; if the two are indistinguishable, the radius
curve is an artefact of permutation rate and says nothing about chemistry.
That second outcome is a clean negative and is reported as one. The table is
therefore keyed on moved fraction as well as radius, because moved fraction is
the quantity that confounds it.

CATHEPSIN IS UNDERPOWERED FOR THIS TEST and is marked in every table. Its
pairing effect is about 8 Recall@10 points against per-cell noise of roughly 2,
and its retained fractions are non-monotone across radii. It is in the sweep
because the family-level signed-rank test needs seven families to have a floor
below 5%, not because any single number of its own is informative.

A FOURTH CAVEAT THE NUMBERS CANNOT REMOVE. A neighbourhood permutation leaves
the auxiliary column correlated with truth at the achieved Spearman reported
here, and the manuscript's own auxiliary-quality curve says a column well above
the quality threshold should still help. So a retained fraction near 1 is
partly predictable from the quality axis alone and is weaker evidence than it
looks; a retained fraction near 0 *despite* a high achieved correlation is the
informative outcome, because the quality axis predicts the opposite.

Conventions follow ``scripts/decompose_design.py::summarise`` (mean, 95% t
interval, two-sided Wilcoxon signed-rank across families) and
``scripts/family_inference_audit.py::to_families`` (the inference unit is the
family; two budgets on one family are averaged, not counted twice).

Families and budgets are discovered from the files on disk and keyed by name
throughout. Nothing here indexes a sorted array by the position of a hard-coded
family, which is the bug class this repository has been bitten by before.

Writes ``results/neighbour_null.json``.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SWEEP = RESULTS / "neighbour"
OUT = RESULTS / "neighbour_null.json"

# The two reference conditions the retained fraction is measured between.
REAL = "winleak_{family}_b{budget}.json"          # measured auxiliary values
GLOBAL = "sdrefu_{family}_b{budget}_shuf.json"    # whole-library permutation

# Below this, the retained fraction has no stable scale: dividing by a pairing
# effect of about zero turns noise into an arbitrarily large ratio. Cells under
# it are reported and excluded from the ratio, never silently dropped.
MIN_PAIRING_EFFECT = 1.0   # Recall@10 points

# A cell where most compounds cannot be permuted is not a null. Flagged, kept
# in the table, excluded from nothing -- the reader decides.
SINGLETON_ALARM = 0.6

# Families whose own numbers are too noisy to carry a conclusion, marked in
# every table rather than silently dropped. Cathepsin's clean pool is 167
# compounds at history 20; its pairing effect is about 8 Recall@10 points
# against per-cell noise of roughly 2, and its retained fractions do not order
# with radius. It is in the sweep because seven families are what give the
# signed-rank test a floor below 5%, not because any one of its cells is
# informative. This is a statement about statistical power, so it is a
# judgement recorded here in the open rather than a threshold applied to the
# data after seeing it.
UNDERPOWERED = ("cathepsin",)

CELL_RE = re.compile(r"^nb_(?P<family>[a-z0-9]+)_b(?P<budget>\d+)_r(?P<radius>[0-9.]+)\.json$")


def gain(path: Path) -> float:
    """Mean Recall@10 gain of ``mt`` over ``stl``, in percentage points.

    Paired within the file: both arms saw the same histories, initial designs
    and seeds, so the difference is the surrogate.
    """
    with path.open() as fh:
        arms = json.load(fh)["arms"]
    mt = np.asarray(arms["mt"]["recall"], float) * 100.0
    stl = np.asarray(arms["stl"]["recall"], float) * 100.0
    return float((mt - stl).mean())


def summarise(values: np.ndarray) -> dict:
    """Family-level mean, 95% t interval, Wilcoxon p, sign count.

    Same conventions as ``decompose_design.summarise``, returned as numbers
    rather than LaTeX because this script's output is read, not typeset.
    """
    values = np.asarray(values, float)
    n = len(values)
    mean = float(values.mean())
    if n < 2 or np.allclose(values, values[0]):
        return {"n": n, "mean": mean, "ci_low": mean, "ci_high": mean,
                "p_wilcoxon": None, "n_positive": int((values > 0).sum())}
    half = float(t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))
    try:
        p = float(wilcoxon(values, alternative="two-sided", method="auto").pvalue)
    except ValueError:          # every value exactly zero
        p = 1.0
    return {"n": n, "mean": mean, "ci_low": mean - half, "ci_high": mean + half,
            "p_wilcoxon": p, "n_positive": int((values > 0).sum())}


def by_family(cells: dict[tuple[str, int], float]) -> dict[str, float]:
    """Budget cells -> one value per family, averaging the budgets.

    Matches ``family_inference_audit.to_families``: two budgets on one family
    are not independent observations of the family, so they are averaged.
    """
    agg: dict[str, list[float]] = defaultdict(list)
    for (family, _budget), value in cells.items():
        agg[family].append(value)
    return {f: float(np.mean(v)) for f, v in sorted(agg.items())}


def collect() -> dict:
    """Read every sweep cell on disk, keyed by (radius, family, budget)."""
    if not SWEEP.is_dir():
        raise SystemExit(f"no sweep directory at {SWEEP.relative_to(ROOT)}; "
                         "run experiments/10_neighbour_null.sh first")
    cells: dict[float, dict[tuple[str, int], dict]] = defaultdict(dict)
    skipped = []
    for path in sorted(SWEEP.glob("nb_*.json")):
        m = CELL_RE.match(path.name)
        if not m:
            skipped.append(path.name)
            continue
        family, budget, radius = m["family"], int(m["budget"]), float(m["radius"])
        real = RESULTS / REAL.format(family=family, budget=budget)
        glob_ = RESULTS / GLOBAL.format(family=family, budget=budget)
        if not (real.exists() and glob_.exists()):
            skipped.append(f"{path.name} (missing {real.name} or {glob_.name})")
            continue
        with path.open() as fh:
            art = json.load(fh)
        diag = art.get("neighbour_null")
        if diag is None:
            skipped.append(f"{path.name} (no neighbour_null diagnostics)")
            continue
        g_nb, g_real, g_glob = gain(path), gain(real), gain(glob_)
        effect = g_real - g_glob
        # The matched-correlation noise control, where experiment 11 has run
        # it. Same cell, same history design, same achieved correlation,
        # error spread over every compound instead of confined to identity.
        ctrl = SWEEP / f"nbq_{family}_b{budget}_r{m['radius']}.json"
        g_ctrl = gain(ctrl) if ctrl.exists() else None
        rho_ctrl = (json.loads(ctrl.read_text())
                    .get("aux_quality_achieved") if ctrl.exists() else None)
        # The rate-matched random control: same moved fraction, replacements
        # chosen without regard to chemistry. The comparison that carries the
        # claim, so its own match quality travels with it.
        rm = SWEEP / f"rm_{family}_b{budget}_r{m['radius']}.json"
        rm_diag = (json.loads(rm.read_text()).get("rate_matched_null")
                   if rm.exists() else None)
        g_rm = gain(rm) if rm_diag else None
        cells[radius][(family, budget)] = {
            "gain_rate_matched": g_rm,
            "retained_rate_matched": ((g_rm - g_glob) / effect
                                      if g_rm is not None
                                      and abs(effect) >= MIN_PAIRING_EFFECT
                                      else None),
            "rate_matched_moved_fraction": (rm_diag or {}).get("moved_fraction"),
            "rate_matched_target_fraction": (rm_diag or {}).get("target_move_fraction"),
            "rate_matched_match_error": (rm_diag or {}).get("match_error"),
            "rate_matched_correlation": (rm_diag or {}).get("achieved_correlation_mean"),
            "gain_matched_noise": g_ctrl,
            "retained_matched_noise": ((g_ctrl - g_glob) / effect
                                       if g_ctrl is not None
                                       and abs(effect) >= MIN_PAIRING_EFFECT
                                       else None),
            "achieved_correlation_matched_noise": rho_ctrl,
            # The match is on Spearman against the neighbourhood run in this
            # same cell. Stored as a miss, exactly as the rate match is, so a
            # reader can check "equally correlated" instead of taking it.
            "matched_noise_correlation_error": (
                rho_ctrl - diag["achieved_correlation_mean"]
                if rho_ctrl is not None
                and diag.get("achieved_correlation_mean") is not None else None),
            "family": family, "budget": budget, "radius": radius,
            "gain_neighbour": g_nb, "gain_real": g_real,
            "gain_global_shuffle": g_glob, "pairing_effect": effect,
            "retained": ((g_nb - g_glob) / effect
                         if abs(effect) >= MIN_PAIRING_EFFECT else None),
            "singleton_fraction": diag.get("singleton_fraction"),
            "history_singleton_fraction": diag.get("history_singleton_fraction"),
            "moved_fraction": diag.get("moved_fraction"),
            "achieved_correlation": diag.get("achieved_correlation_mean"),
            "n_groups": diag.get("n_groups"),
            "size_max": diag.get("size_max"),
            "size_median": diag.get("size_median"),
            "repeats": art.get("repeats"),
            "history": art.get("history"),
            "n_pool": art.get("n_pool"),
        }
    return {"cells": cells, "skipped": skipped}


def main() -> None:
    found = collect()
    cells = found["cells"]
    if not cells:
        raise SystemExit("no usable sweep cells found")

    report = {"min_pairing_effect": MIN_PAIRING_EFFECT,
              "underpowered_families": list(UNDERPOWERED),
              "singleton_alarm": SINGLETON_ALARM,
              "skipped": found["skipped"], "radii": {}}

    for radius in sorted(cells):
        at_r = cells[radius]
        gains = by_family({k: v["gain_neighbour"] for k, v in at_r.items()})
        usable = {k: v["retained"] for k, v in at_r.items()
                  if v["retained"] is not None}
        retained = by_family(usable) if usable else {}
        diag_mean = {
            name: float(np.mean([v[name] for v in at_r.values()]))
            for name in ("singleton_fraction", "history_singleton_fraction",
                         "moved_fraction", "achieved_correlation")}
        worst_singleton = max(at_r.values(), key=lambda v: v["singleton_fraction"])
        # --- the rate-matched comparison, paired within each cell ------------
        rm_pairs = {k: (v["retained"], v["retained_rate_matched"])
                    for k, v in at_r.items()
                    if v["retained"] is not None
                    and v["retained_rate_matched"] is not None}
        rate_matched = None
        if rm_pairs:
            nb_f = by_family({k: v[0] for k, v in rm_pairs.items()})
            rm_f = by_family({k: v[1] for k, v in rm_pairs.items()})
            fams_r = sorted(nb_f)
            # neighbour minus rate-matched: POSITIVE means chemical similarity
            # bought something that a random partner at the same rate did not.
            diff = np.array([nb_f[f] - rm_f[f] for f in fams_r])
            errs = [v["rate_matched_match_error"] for k, v in at_r.items()
                    if k in rm_pairs and v["rate_matched_match_error"] is not None]
            rate_matched = {
                "neighbour_retained": summarise(np.array([nb_f[f] for f in fams_r])),
                "rate_matched_retained": summarise(np.array([rm_f[f] for f in fams_r])),
                "difference": summarise(diff),
                "per_family_neighbour": nb_f, "per_family_rate_matched": rm_f,
                "match_error_mean": float(np.mean(errs)) if errs else None,
                "match_error_worst": (float(max(errs, key=abs)) if errs else None),
                "moved_fraction_neighbour": float(np.mean(
                    [v["moved_fraction"] for k, v in at_r.items() if k in rm_pairs])),
                "moved_fraction_rate_matched": float(np.mean(
                    [v["rate_matched_moved_fraction"] for k, v in at_r.items()
                     if k in rm_pairs])),
                "correlation_neighbour": float(np.mean(
                    [v["achieved_correlation"] for k, v in at_r.items() if k in rm_pairs])),
                "correlation_rate_matched": float(np.mean(
                    [v["rate_matched_correlation"] for k, v in at_r.items()
                     if k in rm_pairs])),
            }
            # Same contrast with the underpowered families taken out, so the
            # headline cannot be an artefact of the noisiest block. Reported
            # alongside rather than instead: dropping a family is a choice,
            # and both versions should be visible when it is made.
            solid = [f for f in fams_r if f not in UNDERPOWERED]
            if len(solid) >= 2:
                rate_matched["difference_excluding_underpowered"] = summarise(
                    np.array([nb_f[f] - rm_f[f] for f in solid]))
                rate_matched["families_excluded"] = sorted(
                    set(fams_r) - set(solid))

        # --- the same two contrasts in Recall@10 POINTS -------------------
        # The retained fraction divides one noisy estimate by another, which
        # reads as an identified quantity and is not one. These are the
        # primary statistics: a difference of measured gains, in the unit the
        # campaign measures, with its own interval. The fraction stays below
        # as a derived convenience and carries no inference.
        points = {}
        for name, key in (("rate_matched", "gain_rate_matched"),
                          ("matched_noise", "gain_matched_noise")):
            pairs = {k: (v["gain_neighbour"], v[key]) for k, v in at_r.items()
                     if v[key] is not None}
            if not pairs:
                continue
            a = by_family({k: v[0] for k, v in pairs.items()})
            b = by_family({k: v[1] for k, v in pairs.items()})
            fs = sorted(a)
            solid = [f for f in fs if f not in UNDERPOWERED]
            points[name] = {
                "neighbour_gain": summarise(np.array([a[f] for f in fs])),
                "control_gain": summarise(np.array([b[f] for f in fs])),
                "delta": summarise(np.array([a[f] - b[f] for f in fs])),
                "per_family_delta": {f: a[f] - b[f] for f in fs},
                "delta_excluding_underpowered": (
                    summarise(np.array([a[f] - b[f] for f in solid]))
                    if len(solid) >= 2 else None),
            }

        ctrl_pairs = {k: (v["retained"], v["retained_matched_noise"])
                      for k, v in at_r.items()
                      if v["retained"] is not None
                      and v["retained_matched_noise"] is not None}
        control = None
        if ctrl_pairs:
            nb_f = by_family({k: v[0] for k, v in ctrl_pairs.items()})
            no_f = by_family({k: v[1] for k, v in ctrl_pairs.items()})
            fams_c = sorted(nb_f)
            # neighbour minus matched noise, so a POSITIVE value means the
            # structure of the error matters beyond its scalar correlation:
            # chemistry-preserving error is less damaging than diffuse error
            # of the same magnitude. Sign fixed before the data existed.
            diff = np.array([nb_f[f] - no_f[f] for f in fams_c])
            cerrs = [v["matched_noise_correlation_error"] for k, v in at_r.items()
                     if k in ctrl_pairs
                     and v["matched_noise_correlation_error"] is not None]
            control = {
                "neighbour_retained": summarise(np.array([nb_f[f] for f in fams_c])),
                "matched_noise_retained": summarise(np.array([no_f[f] for f in fams_c])),
                "difference": summarise(diff),
                "per_family_neighbour": nb_f, "per_family_matched_noise": no_f,
                "achieved_correlation_matched_noise": float(np.mean(
                    [v["achieved_correlation_matched_noise"] for v in at_r.values()
                     if v["achieved_correlation_matched_noise"] is not None])),
                "correlation_neighbour": float(np.mean(
                    [v["achieved_correlation"] for k, v in at_r.items()
                     if k in ctrl_pairs])),
                "correlation_error_mean": float(np.mean(cerrs)) if cerrs else None,
                "correlation_error_worst": (float(max(cerrs, key=abs))
                                            if cerrs else None),
                "moved_fraction_neighbour": float(np.mean(
                    [v["moved_fraction"] for k, v in at_r.items() if k in ctrl_pairs])),
            }
            solid = [f for f in fams_c if f not in UNDERPOWERED]
            if len(solid) >= 2:
                control["difference_excluding_underpowered"] = summarise(
                    np.array([nb_f[f] - no_f[f] for f in solid]))
        report["radii"][f"{radius:g}"] = {
            "contrasts_in_points": points,
            "rate_matched_control": rate_matched,
            "matched_noise_control": control,
            "gain": {**summarise(np.array(list(gains.values()))),
                     "per_family": gains},
            "retained_fraction": ({**summarise(np.array(list(retained.values()))),
                                   "per_family": retained}
                                  if retained else None),
            "excluded_small_effect": sorted(
                f"{k[0]}_b{k[1]}" for k in at_r if at_r[k]["retained"] is None),
            "diagnostics_mean": diag_mean,
            "worst_singleton_cell": {
                "cell": f"{worst_singleton['family']}_b{worst_singleton['budget']}",
                "singleton_fraction": worst_singleton["singleton_fraction"],
                "moved_fraction": worst_singleton["moved_fraction"]},
            "cells": {f"{k[0]}_b{k[1]}": v for k, v in sorted(at_r.items())},
        }

    # ---------------------------------------------------------------- printing
    any_r = next(iter(cells.values()))
    fams = sorted({k[0] for v in cells.values() for k in v})
    n_cells = sum(len(v) for v in cells.values())
    print(f"neighbourhood-permutation null: {n_cells} cells, "
          f"{len(fams)} families ({', '.join(fams)}), "
          f"{len(cells)} radii; {any_r[next(iter(any_r))]['repeats']} repeats/cell")
    if found["skipped"]:
        print(f"  skipped: {', '.join(found['skipped'])}")

    print("\nReference conditions, per family (Recall@10 points over stl):")
    ref_real = by_family({k: v["gain_real"] for v in cells.values() for k, v in v.items()})
    ref_glob = by_family({k: v["gain_global_shuffle"] for v in cells.values()
                          for k, v in v.items()})
    print(f"  {'family':<12}{'real':>9}{'global shuf':>14}{'pairing effect':>17}")
    for f in sorted(ref_real):
        print(f"  {f:<12}{ref_real[f]:+9.2f}{ref_glob[f]:+14.2f}"
              f"{ref_real[f] - ref_glob[f]:+17.2f}")
    allf = np.array([ref_real[f] - ref_glob[f] for f in sorted(ref_real)])
    s = summarise(allf)
    print(f"  {'mean':<12}{np.mean(list(ref_real.values())):+9.2f}"
          f"{np.mean(list(ref_glob.values())):+14.2f}{s['mean']:+17.2f}")

    # ---- PRIMARY: both contrasts in Recall@10 points. Printed first and
    # alone in its own block, because a difference of measured gains is an
    # estimate of a thing, and a ratio of two noisy gains is not.
    print("\n" + "=" * 78)
    print("PRIMARY CONTRASTS, in Recall@10 points over stl, family-level.")
    print("Neighbourhood permutation minus each control, paired within cell "
          "and averaged to\none value per family before the test. These are "
          "the quotable numbers. The retained\nfractions further down divide "
          "one noisy estimate by another and carry no inference.")
    print("=" * 78)
    head = (f"{'radius':>7}  {'contrast':<16}{'nb':>8}{'ctrl':>8}"
            f"{'nb-ctrl':>9}{'95% CI':>18}{'p':>8}{'+/n':>6}"
            f"{'excl. cathepsin':>24}")
    print(head)
    print("-" * len(head))
    pretty = {"rate_matched": "vs rate-matched", "matched_noise": "vs matched-rho"}
    for key, blk in report["radii"].items():
        for name, c in blk["contrasts_in_points"].items():
            d = c["delta"]
            ptxt = f"{d['p_wilcoxon']:.3f}" if d["p_wilcoxon"] is not None else "n/a"
            ex = c["delta_excluding_underpowered"]
            extxt = (f"{ex['mean']:+.2f} [{ex['ci_low']:+.2f},{ex['ci_high']:+.2f}]"
                     if ex else "")
            print(f"{key:>7}  {pretty[name]:<16}{c['neighbour_gain']['mean']:>+8.2f}"
                  f"{c['control_gain']['mean']:>+8.2f}{d['mean']:>+9.2f}"
                  f"{f'[{d['ci_low']:+.2f},{d['ci_high']:+.2f}]':>18}"
                  f"{ptxt:>8}{f"{d['n_positive']}/{d['n']}":>6}{extxt:>24}")
    print("  A p of 0.016 at n=7 is the two-sided signed-rank exact floor, and "
          "is reached\n  here because all seven families fell the same way, "
          "not because seven families\n  were available. A split result at "
          "n=7 does not reach it.")

    # ---- the comparison that gates the experiment, printed before anything
    # that could be read as a result on its own.
    rm_rows = [(k, b["rate_matched_control"]) for k, b in report["radii"].items()
               if b["rate_matched_control"]]
    print("\n" + "=" * 78)
    print("RATE-MATCHED CONTROL -- read this before the radius curve.")
    print("Same fraction of auxiliary values permuted, replacements chosen at "
          "random\ninstead of from a chemical neighbourhood. `nb-rm` positive "
          "means chemical\nsimilarity bought something a random partner at the "
          "same rate did not.\n`miss` is the worst gap between the control's "
          "achieved moved fraction and its\ntarget, so the match itself is "
          "auditable.")
    print("=" * 78)
    if not rm_rows:
        print("  NOT YET RUN. Until experiments/12_rate_matched_control.sh has "
              "produced\n  cells, the radius curve below cannot be "
              "distinguished from an artefact of\n  how much of the column was "
              "permuted, and must not be quoted.")
    else:
        head = (f"{'radius':>7}{'moved nb':>10}{'moved rm':>10}{'miss':>8}"
                f"{'nb ret':>9}{'rm ret':>9}{'nb-rm':>8}{'95% CI':>18}"
                f"{'p':>8}{'+/n':>6}{'rho nb':>8}{'rho rm':>8}")
        print(head)
        print("-" * len(head))
        for key, c in rm_rows:
            d = c["difference"]
            ptxt = f"{d['p_wilcoxon']:.3f}" if d["p_wilcoxon"] is not None else "n/a"
            miss = c["match_error_worst"]
            print(f"{key:>7}{c['moved_fraction_neighbour']:>10.1%}"
                  f"{c['moved_fraction_rate_matched']:>10.1%}"
                  f"{miss:>+8.1%}"
                  f"{c['neighbour_retained']['mean']:>9.2f}"
                  f"{c['rate_matched_retained']['mean']:>9.2f}"
                  f"{d['mean']:>+8.2f}"
                  f"{f'[{d['ci_low']:+.2f},{d['ci_high']:+.2f}]':>18}"
                  f"{ptxt:>8}{f"{d['n_positive']}/{d['n']}":>6}"
                  f"{c['correlation_neighbour']:>+8.3f}"
                  f"{c['correlation_rate_matched']:>+8.3f}")
        worst = max((abs(c["match_error_worst"]) for _, c in rm_rows
                     if c["match_error_worst"] is not None), default=0.0)
        ex = [(k, c["difference_excluding_underpowered"]) for k, c in rm_rows
              if "difference_excluding_underpowered" in c]
        if ex:
            print(f"  excluding {', '.join(UNDERPOWERED)}:  "
                  + "   ".join(f"r={k}: {d['mean']:+.2f} "
                               f"[{d['ci_low']:+.2f},{d['ci_high']:+.2f}] "
                               f"{d['n_positive']}/{d['n']}" for k, d in ex))
        if worst > 0.05:
            print(f"  WARNING: worst moved-fraction miss is {worst:.1%}; the "
                  "control is not rate-matched\n  in that cell and its "
                  "comparison should not be read.")

    # ---- the second gate: does the STRUCTURE of the error matter, or only
    # its scalar correlation with truth?
    mn_rows = [(k, b["matched_noise_control"]) for k, b in report["radii"].items()
               if b["matched_noise_control"]]
    print("\n" + "=" * 78)
    print("MATCHED-CORRELATION CONTROL -- the second gate.")
    print("The same column degraded by noise to the SAME achieved Spearman, so "
          "the error is\nspread over every compound instead of confined to "
          "compound identity. Falsification\ncondition, fixed before the run: "
          "`nb-mn` significantly positive means the structure\nof the error "
          "matters beyond its correlation, and `chemistry-level information` "
          "names\na mechanism. A CI spanning zero means correlation with truth "
          "is a sufficient\nstatistic -- the limiting result stands, but the "
          "mechanism must be stated as\ncorrelation preservation, not chemical "
          "structure.")
    print("=" * 78)
    if not mn_rows:
        print("  NOT YET RUN (experiments/11_neighbour_quality_control.sh). "
              "Until it has cells,\n  'chemistry is doing the work' and "
              "'retained correlation is doing the work' are\n  the same "
              "measurement and neither may be named as the mechanism.")
    else:
        head = (f"{'radius':>7}{'rho nb':>9}{'rho mn':>9}{'miss':>8}"
                f"{'nb ret':>9}{'mn ret':>9}{'nb-mn':>8}{'95% CI':>18}"
                f"{'p':>8}{'+/n':>6}{'moved nb':>10}")
        print(head)
        print("-" * len(head))
        for key, c in mn_rows:
            d = c["difference"]
            ptxt = f"{d['p_wilcoxon']:.3f}" if d["p_wilcoxon"] is not None else "n/a"
            print(f"{key:>7}{c['correlation_neighbour']:>+9.3f}"
                  f"{c['achieved_correlation_matched_noise']:>+9.3f}"
                  f"{c['correlation_error_worst']:>+8.3f}"
                  f"{c['neighbour_retained']['mean']:>9.2f}"
                  f"{c['matched_noise_retained']['mean']:>9.2f}"
                  f"{d['mean']:>+8.2f}"
                  f"{f'[{d['ci_low']:+.2f},{d['ci_high']:+.2f}]':>18}"
                  f"{ptxt:>8}{f"{d['n_positive']}/{d['n']}":>6}"
                  f"{c['moved_fraction_neighbour']:>10.1%}")
        exn = [(k, c["difference_excluding_underpowered"]) for k, c in mn_rows
               if "difference_excluding_underpowered" in c]
        if exn:
            print(f"  excluding {', '.join(UNDERPOWERED)}:  "
                  + "   ".join(f"r={k}: {d['mean']:+.2f} "
                               f"[{d['ci_low']:+.2f},{d['ci_high']:+.2f}] "
                               f"{d['n_positive']}/{d['n']}" for k, d in exn))
        cworst = max((abs(c["correlation_error_worst"]) for _, c in mn_rows
                      if c["correlation_error_worst"] is not None), default=0.0)
        if cworst > 0.03:
            print(f"  WARNING: worst correlation miss is {cworst:.3f}; the two "
                  "columns are not equally\n  correlated in that cell and its "
                  "comparison should not be read.")

    print("\nGain under the neighbourhood null, and the fraction of the pairing "
          "effect it retains.")
    print("Diagnostics are means over the cells at that radius; `worst sing.` "
          "is the single worst cell.")
    head = (f"{'radius':>7}{'gain':>9}{'95% CI':>18}{'p':>8}{'+/n':>7}"
            f"{'retained':>10}{'95% CI':>18}{'sing.':>8}{'worst cell':>22}"
            f"{'moved':>8}{'rho':>8}")
    print(head)
    print("-" * len(head))
    for key, blk in report["radii"].items():
        g, r = blk["gain"], blk["retained_fraction"]
        d = blk["diagnostics_mean"]
        w = blk["worst_singleton_cell"]
        rtxt = (f"{r['mean']:10.2f}"
                f"{f'[{r['ci_low']:+.2f},{r['ci_high']:+.2f}]':>18}"
                if r else f"{'n/a':>10}{'':>18}")
        ptxt = f"{g['p_wilcoxon']:.3f}" if g["p_wilcoxon"] is not None else "n/a"
        flag = " !" if d["singleton_fraction"] > SINGLETON_ALARM else ""
        print(f"{key:>7}{g['mean']:+9.2f}"
              f"{f'[{g['ci_low']:+.2f},{g['ci_high']:+.2f}]':>18}"
              f"{ptxt:>8}{f"{g['n_positive']}/{g['n']}":>7}{rtxt}"
              f"{d['singleton_fraction']:>7.1%}{flag if flag else ' '}"
              f"{f'{w['singleton_fraction']:.0%} {w['cell']}':>21}"
              f"{d['moved_fraction']:>8.1%}{d['achieved_correlation']:>+8.3f}")

    for key, blk in report["radii"].items():
        if blk["excluded_small_effect"]:
            print(f"  r={key}: excluded from the retained fraction (pairing "
                  f"effect under {MIN_PAIRING_EFFECT:g} points): "
                  f"{', '.join(blk['excluded_small_effect'])}")
        if blk["worst_singleton_cell"]["singleton_fraction"] > SINGLETON_ALARM:
            print(f"  r={key}: {blk['worst_singleton_cell']['cell']} has "
                  f"{blk['worst_singleton_cell']['singleton_fraction']:.0%} of "
                  "compounds alone in their neighbourhood -- that cell's null "
                  "is close to the identity and should not be read as evidence")

    shown = [(k, b["matched_noise_control"]) for k, b in report["radii"].items()
             if b["matched_noise_control"]]
    if shown:
        print("\nMatched-correlation noise control (experiment 11): the same "
              "column degraded\nby noise to the same achieved correlation, so "
              "the error is spread over every\ncompound instead of confined to "
              "compound identity. A large positive difference\nmeans "
              "correlation-with-truth does not explain the collapse.")
        print(f"  {'radius':>7}{'neighbour':>11}{'matched noise':>15}"
              f"{'difference':>12}{'95% CI':>20}{'p':>8}{'+/n':>7}{'rho ctrl':>10}")
        for key, c in shown:
            d = c["difference"]
            ptxt = f"{d['p_wilcoxon']:.3f}" if d["p_wilcoxon"] is not None else "n/a"
            print(f"  {key:>7}{c['neighbour_retained']['mean']:>11.2f}"
                  f"{c['matched_noise_retained']['mean']:>15.2f}"
                  f"{d['mean']:>+12.2f}"
                  f"{f'[{d['ci_low']:+.2f},{d['ci_high']:+.2f}]':>20}"
                  f"{ptxt:>8}{f"{d['n_positive']}/{d['n']}":>7}"
                  f"{c['achieved_correlation_matched_noise']:>+10.3f}")

    # ---- retained against MOVED FRACTION, not radius: moved fraction is the
    # quantity that confounds the curve, so it is the x-axis that matters.
    print("\nRetained fraction against MOVED fraction, every cell, sorted by "
          "how much actually\nmoved. This is the view the radius table cannot "
          "give: if retention tracks moved\nfraction rather than chemistry, it "
          "shows up here as the neighbour and rate-matched\ncolumns falling "
          "together. `*` marks a cell from an underpowered family.")
    rows = []
    for radius, at_r in cells.items():
        for (fam, bud), v in at_r.items():
            rows.append((v["moved_fraction"], radius, fam, bud, v))
    head = (f"  {'moved':>7}{'cell':>16}{'rad':>6}{'sing.':>7}"
            f"{'nb ret':>9}{'rm ret':>9}{'nb-rm':>8}{'rho nb':>8}{'rho rm':>8}")
    print(head)
    print("  " + "-" * (len(head) - 2))
    for moved, radius, fam, bud, v in sorted(rows, reverse=True):
        mark = "*" if fam in UNDERPOWERED else " "
        nb = f"{v['retained']:9.2f}" if v["retained"] is not None else f"{'n/a':>9}"
        rm = (f"{v['retained_rate_matched']:9.2f}"
              if v["retained_rate_matched"] is not None else f"{'--':>9}")
        dd = (f"{v['retained'] - v['retained_rate_matched']:+8.2f}"
              if v["retained"] is not None
              and v["retained_rate_matched"] is not None else f"{'--':>8}")
        rrm = (f"{v['rate_matched_correlation']:+8.3f}"
               if v["rate_matched_correlation"] is not None else f"{'--':>8}")
        print(f"  {moved:>7.1%}{mark + fam + '_b' + str(bud):>16}{radius:>6.1f}"
              f"{v['singleton_fraction']:>7.1%}{nb}{rm}{dd}"
              f"{v['achieved_correlation']:>+8.3f}{rrm}")
    if any(f in UNDERPOWERED for _, _, f, _, _ in rows):
        print(f"  * {', '.join(sorted(UNDERPOWERED))}: pairing effect is small "
              "against per-cell noise and the\n    retained fractions are "
              "non-monotone across radii. Present so the family-level\n    "
              "signed-rank test has its seventh family; not informative alone.")

    print("\nPer-family retained fraction (blank where the pairing effect was "
          "too small to divide by):")
    cols = sorted({f for blk in report["radii"].values()
                   if blk["retained_fraction"]
                   for f in blk["retained_fraction"]["per_family"]})
    print(f"  {'radius':>7}" + "".join(f"{c:>11}" for c in cols))
    for key, blk in report["radii"].items():
        per = blk["retained_fraction"]["per_family"] if blk["retained_fraction"] else {}
        print(f"  {key:>7}" + "".join(
            (f"{per[c]:11.2f}" if c in per else f"{'':>11}") for c in cols))

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
