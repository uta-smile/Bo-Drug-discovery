"""Saved-data revision analyses; no campaigns are launched.

Run ``python scripts/revision_stats.py`` for concise family-level results.
The C5 interaction is a difference of paired design effects, not a comparison
of whether separate within-model tests cross a significance threshold.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "results" / "family_sweep"
# Report order, never the list of families. Which families the sweep holds is a
# property of results/family_sweep, which ``sweep_families`` reads; naming them
# here instead would quietly hold the analysis at six when a seventh family's
# cells are already on disk, and every printed n would still look right.
FAMILY_ORDER = ("mmp", "dpp", "cyp", "hdac", "pi3k", "jak")
# Every cell c5 pairs: both history designs under both response qualities.
REQUIRED = frozenset((d, q) for d in ("uniform", "pref1") for q in ("q0", "q1"))
ARMS = ("stl_avoid", "pooled", "mt", "basis")


def sweep_families(root: Path = SWEEP) -> tuple[str, ...]:
    """Families under ``root`` holding every cell c5 pairs.

    ``FAMILY_ORDER`` fixes the order of the ones it names, so adding a family
    appends to the family-level vectors rather than reordering them; the rest
    follow, sorted. A family with only some of its four cells raises, because
    dropping it silently would report a mean over fewer families than the n
    printed beside it.
    """
    seen: dict[str, set[tuple[str, str]]] = {}
    for path in sorted(root.glob("fam_*_*_q*.json")):
        parts = path.stem.split("_")
        if len(parts) != 4:
            continue
        _, fam, design, q = parts
        seen.setdefault(fam, set()).add((design, q))
    complete = {f for f, got in seen.items() if REQUIRED <= got}
    partial = sorted(set(seen) - complete)
    if partial:
        raise ValueError(
            f"{root} holds an incomplete cell set for {', '.join(partial)}; "
            "c5 pairs pref1 against uniform under both q0 and q1, so a family "
            "missing any of the four cannot enter it")
    if not complete:
        raise ValueError(f"{root} holds no complete family cell set")
    ordered = [f for f in FAMILY_ORDER if f in complete]
    return tuple(ordered + sorted(complete.difference(ordered)))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm adjusted p values, preserving labels and monotonicity."""
    ordered = sorted(pvalues, key=pvalues.get)
    result = {}
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * pvalues[key]))
        result[key] = running
    return result


def summary(values) -> dict:
    """Two-sided exact paired sign-flip test and descriptive t interval."""
    x = np.asarray(values, float)
    if x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("expected a nonempty finite family-level vector")
    observed = abs(float(x.mean()))
    null = np.array([abs(float(np.mean(x * signs)))
                     for signs in product((-1, 1), repeat=len(x))])
    p = float(np.mean(null >= observed - 1e-12))
    sem = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    half = float(t.ppf(.975, len(x) - 1) * sem) if len(x) > 1 else 0.0
    loo = [float(np.delete(x, i).mean()) for i in range(len(x))]
    return {"n": len(x), "mean": float(x.mean()),
            "ci95": [float(x.mean() - half), float(x.mean() + half)],
            "p_signflip": p, "positive": int((x > 0).sum()),
            "loo_range": [min(loo), max(loo)],
            "values": x.tolist()}


def load_cell(family: str, design: str, q: str, *, root: Path = SWEEP) -> dict:
    path = root / f"fam_{family}_{design}_{q}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def gain(cell: dict, arm: str, metric: str) -> float:
    arms = cell["arms"]
    a = np.asarray(arms[arm][metric], float)
    b = np.asarray(arms["stl"][metric], float)
    if a.shape != b.shape or not len(a):
        raise ValueError(f"unpaired {arm}/{metric} campaigns")
    return float(np.mean(a - b)) * (100.0 if metric == "recall" else 1.0)


def c5(metric: str = "recall", *, root: Path = SWEEP,
       families=None) -> dict:
    if metric not in ("recall", "auc"):
        raise ValueError("saved sweep supports recall and auc only")
    # Resolved here rather than in the signature: a default evaluated at import
    # would freeze the family list at whatever was on disk when the module was
    # first imported, and would read the filesystem merely to import it.
    if families is None:
        families = sweep_families(root)
    effects = {q: {arm: [] for arm in ARMS} for q in ("q0", "q1")}
    for fam in families:
        for q in effects:
            uniform = load_cell(fam, "uniform", q, root=root)
            preferred = load_cell(fam, "pref1", q, root=root)
            for arm in ARMS:
                effects[q][arm].append(gain(preferred, arm, metric)
                                       - gain(uniform, arm, metric))
    out = {"metric": metric, "families": list(families), "design_effects": {},
           "interactions": {}}
    for q in effects:
        out["design_effects"][q] = {arm: summary(v) for arm, v in effects[q].items()}
        tests = {}
        for arm in ("mt", "pooled", "stl_avoid"):
            # A positive contrast means Basis loses less under preferential
            # history than the named comparator.
            tests[f"basis_minus_{arm}"] = summary(
                np.asarray(effects[q]["basis"]) - np.asarray(effects[q][arm]))
        adjusted = holm({key: v["p_signflip"] for key, v in tests.items()})
        for key, value in tests.items():
            value["p_holm_3"] = adjusted[key]
        out["interactions"][q] = tests
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print full machine-readable analysis")
    args = parser.parse_args()
    output = {metric: c5(metric) for metric in ("recall", "auc")}
    if args.json:
        print(json.dumps(output, indent=2))
        return
    for metric, data in output.items():
        unit = "percentage points" if metric == "recall" else "AUC units"
        print(f"C5 {metric} ({unit}; n={len(data['families'])} families)")
        for q in ("q0", "q1"):
            for label, s in data["interactions"][q].items():
                print(f"  {q} {label}: {s['mean']:+.3f} "
                      f"CI [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] "
                      f"p={s['p_signflip']:.4f} Holm={s['p_holm_3']:.4f} "
                      f"LOO [{s['loo_range'][0]:+.3f}, {s['loo_range'][1]:+.3f}]")
    print("C5 tests are exploratory; Holm correction applies within each q/metric's three architecture contrasts.")
    print("Recall@k for k other than 10 and best discovered activity require campaign trajectories, absent from these saved cells.")


if __name__ == "__main__":
    main()
