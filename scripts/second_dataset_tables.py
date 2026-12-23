"""C1 on KIBA: the table and every number the prose quotes.

    python scripts/second_dataset_tables.py

Writes, under ``report/generated``:

    table_second_dataset.tex      per-block MM, PP and MM-PP, a tabular body
    macros_second_dataset.tex     the numbers the prose quotes

Reads ``results/kiba_c1/`` as ``scripts/run_kiba_c1.py`` wrote it.

WHAT IS BEING REPRODUCED. The manuscript's C1 is ``MM - PP`` (``CONTRASTS`` in
``scripts/revision_controls_tables.py``), in percentage points of final
Recall@10, on auxiliary responses permuted within each auxiliary target's
*observed* rows. ``MM`` and ``PP`` are plain coregionalised fits on measured and
on permuted responses, so each is the campaign's ``mt`` arm under one condition.

RECALL, NOT AUC. A campaign report carries ``delta_vs_stl``, and it is the AUC
delta, not the recall one: on the first KIBA cell they are +0.160 and +0.063.
The crossed experiment's primary endpoint is final Recall@10, so everything here
is computed from the ``recall`` arrays. Reading the stored field instead would
return a number that is right about a quantity nobody asked for.

AGGREGATION follows the crossed protocol as far as it can go. Average repeats
within a target, then targets within a block. There the ladder stops: the
crossed experiment continues to a vector of family effects and a signed-rank
test over it, and that step is not available here.

**WHY THERE IS NO TEST ACROSS BLOCKS, AND WHY ONE MUST NOT BE ADDED.** The seven
BindingDB families are near-disjoint libraries: median pairwise compound Jaccard
0.0000, and 16 of 21 pairs share no compound at all. The KIBA blocks are seven
views of one library, median pairwise Jaccard about 0.80, and across all large
cached blocks not one pair of 528 falls below 0.20, so this is a property of the
dataset and not of how the panel was chosen. A signed-rank over these blocks
would report unanimity across those views while looking exactly like the
family-level test the manuscript already runs -- in a paper whose fourteen
family-level p-values all sit on their exact-test floor, and which tells the
reader that those p-values report unanimity rather than magnitude. The inference
unit here is the dataset, n = 1. Both overlap figures are emitted as macros so
the caveat in the prose is regenerable rather than remembered.

Nothing below names a block, a family or a count.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dense_block_campaign import FAMILIES  # noqa: E402
from dense_block_h1 import CACHE_DIR, drop_censored  # noqa: E402

CELLS = ROOT / "results" / "kiba_c1"
GEN = ROOT / "report" / "generated"
OUT_TABLE = GEN / "table_second_dataset.tex"
OUT_MACROS = GEN / "macros_second_dataset.tex"

PREFIX = "secondDataset"
CONDITIONS = ("measured", "permuted")
PP = 100.0
"""Recall is a fraction; the manuscript states C1 in percentage points."""


def _mean_by_target(report, arm):
    """Per-target means of final Recall@10, in the order the report lists them.

    The ``recall`` array is target-major -- repeats of target 0, then target 1 --
    which is checked here against the per-target means the report also stores
    rather than assumed from the loop order in the campaign driver.
    """
    names = list(report["per_target"])
    repeats = int(report["repeats"])
    values = np.asarray(report["arms"][arm]["recall"], dtype=float)
    if values.size != repeats * len(names):
        raise SystemExit(f"{arm}: {values.size} recalls for {len(names)} "
                         f"targets x {repeats} repeats")
    means = values.reshape(len(names), repeats).mean(axis=1)
    stored = np.array([report["per_target"][n][f"{arm}_recall"] for n in names])
    if not np.allclose(means, stored, atol=1e-9):
        raise SystemExit(f"{arm}: recall array is not target-major; "
                         "the per-target means do not reproduce")
    return names, means


def _interval(values):
    """Mean and a two-sided 95% Student-t interval over the targets.

    Four targets, three degrees of freedom. The interval is wide and that is the
    honest width: it is the only level of this design at which the units are
    different proteins rather than different draws.
    """
    v = np.asarray(values, dtype=float)
    mean = float(v.mean())
    if v.size < 2:
        return mean, float("nan"), float("nan")
    sem = float(v.std(ddof=1) / np.sqrt(v.size))
    half = float(student_t.ppf(0.975, v.size - 1) * sem)
    return mean, mean - half, mean + half


def load_blocks(panel):
    """Every block whose two conditions are both present, in panel order."""
    out = []
    for block in panel["blocks"]:
        reports = {}
        for condition in CONDITIONS:
            path = CELLS / f"{block['label']}_{condition}.json"
            if not path.exists():
                break
            reports[condition] = json.loads(path.read_text(encoding="utf-8"))
        if len(reports) != len(CONDITIONS):
            continue
        out.append((block, reports))
    return out


def check_pair(block, reports):
    """The two conditions must differ in the permutation and in nothing else.

    The single-task arm never reads an auxiliary response, so at the same seed,
    pool and budget its recall must be *identical* between them, value for
    value. If it is not, the permutation has reached something it should not
    have and the contrast is confounded rather than merely noisy. This is the
    cheapest available check on the whole design and it is run first.
    """
    measured, permuted = reports["measured"], reports["permuted"]
    for key in ("n_pool", "budget", "repeats", "k", "batch", "history"):
        if measured.get(key) != permuted.get(key):
            raise SystemExit(f"{block['label']}: {key} differs between "
                             f"conditions ({measured.get(key)} vs "
                             f"{permuted.get(key)})")
    if list(measured["per_target"]) != list(permuted["per_target"]):
        raise SystemExit(f"{block['label']}: target order differs")
    if measured.get("aux_permutation_scope") is not None:
        raise SystemExit(f"{block['label']}: the measured condition records a "
                         "permutation scope, so it was not the measured arm")
    scope = permuted.get("aux_permutation_scope")
    if scope != "history":
        raise SystemExit(
            f"{block['label']}: permuted condition ran scope {scope!r}; the "
            "manuscript's C1 permutes only the observed auxiliary responses, "
            "which is 'history'. 'library' is a different null.")
    for report in reports.values():
        if not report["audit"]["clean"]:
            raise SystemExit(f"{block['label']}: audit not clean")
        if report["provenance"]["potency"] != "identity":
            raise SystemExit(f"{block['label']}: potency "
                             f"{report['provenance']['potency']!r}; a KIBA "
                             "score needs identity or the objective inverts")
    a = np.asarray(measured["arms"]["stl"]["recall"], dtype=float)
    b = np.asarray(permuted["arms"]["stl"]["recall"], dtype=float)
    if not np.array_equal(a, b):
        raise SystemExit(
            f"{block['label']}: the single-task arm differs between the "
            f"measured and permuted conditions (max |diff| "
            f"{np.abs(a - b).max():.3g}). It cannot read an auxiliary "
            "response, so the permutation has reached the primary and the "
            "contrast is confounded.")


def effects(reports):
    """Per-target ST, MM and PP, and the three contrasts in percentage points."""
    names, st = _mean_by_target(reports["measured"], "stl")
    _, mm = _mean_by_target(reports["measured"], "mt")
    _, pp = _mean_by_target(reports["permuted"], "mt")
    return {
        "targets": names,
        "st": st, "mm": mm, "pp": pp,
        "c1": (mm - pp) * PP,
        "measured_gain": (mm - st) * PP,
        "permuted_gain": (pp - st) * PP,
    }


def compound_overlap(paths):
    """Median and range of pairwise compound Jaccard over a set of blocks."""
    sets = []
    for path in paths:
        sets.append(set(pd.read_csv(path).smiles))
    return _jaccard(sets)


def _jaccard(sets):
    """Median, min, max and count of pairwise Jaccard. NaN below two sets.

    A partial run has one block and so no pairs; that is not a failure, it is
    an overlap statistic that does not exist yet.
    """
    vals = []
    for a, b in itertools.combinations(sets, 2):
        union = len(a | b)
        vals.append(len(a & b) / union if union else 0.0)
    if not vals:
        return float("nan"), float("nan"), float("nan"), 0
    v = np.asarray(vals, dtype=float)
    return float(np.median(v)), float(v.min()), float(v.max()), int(v.size)


def bindingdb_c1_block_paths(panel):
    """Cached blocks of the families the manuscript's C1 ran on."""
    out = []
    for name in panel["bindingdb_c1_families"]:
        key = "-".join(sorted(FAMILIES[name].values())).lower()
        out.append(CACHE_DIR / f"block_{key}.csv")
    return out


def _fmt(value, digits=2, signed=True):
    if not np.isfinite(value):
        return "--"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _ci(lo, hi, digits=2):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "--"
    return f"[{lo:+.{digits}f},{hi:+.{digits}f}]"


def table(rows):
    """A tabular body only, as every generated table here is."""
    lines = []
    for r in rows:
        lines.append(
            f"{r['label']} & {r['n']} & {r['rho']:.3f} & {r['budget']} & "
            f"{r['st']*PP:.1f} & {r['mm']*PP:.1f} & {r['pp']*PP:.1f} & "
            f"{_fmt(r['c1'])} & {_ci(r['c1_lo'], r['c1_hi'])} \\\\")
    return "\n".join(lines) + "\n"


def macros(rows, panel, overlap_kiba, overlap_bdb):
    """Every number the prose may quote, as a macro.

    Macro names are letters only. TeX takes no digits in a control sequence, so
    a name built from a label like ``k02`` would not fail loudly, it would fail
    at the point of use far from here -- which is why nothing below is built
    from a block label.
    """
    c1 = np.array([r["c1"] for r in rows], dtype=float)
    mg = np.array([r["measured_gain"] for r in rows], dtype=float)
    pg = np.array([r["permuted_gain"] for r in rows], dtype=float)
    rho = np.array([r["rho"] for r in rows], dtype=float)
    pool = np.array([r["n"] for r in rows], dtype=int)

    values = {
        "Blocks": len(rows),
        "Targets": sum(r["n_targets"] for r in rows),
        "Repeats": int(panel["repeats"]),
        "History": int(panel["history"]),
        "PoolMin": int(pool.min()),
        "PoolMax": int(pool.max()),
        "RhoMin": f"{rho.min():.3f}",
        "RhoMax": f"{rho.max():.3f}",
        "BudgetFraction": f"{panel['budget_fraction']:.2f}",
        "CoverageMin": f"{3 * panel['history'] / pool.max():.3f}",
        "CoverageMax": f"{3 * panel['history'] / pool.min():.3f}",
        # The three contrasts, as a descriptive mean over blocks and a range.
        # Not an interval: the blocks are not independent, and a t-interval over
        # them would imply they were.
        "COne": _fmt(float(c1.mean())),
        "COneMin": _fmt(float(c1.min())),
        "COneMax": _fmt(float(c1.max())),
        "COnePositive": int((c1 > 0).sum()),
        "MeasuredGain": _fmt(float(mg.mean())),
        "MeasuredGainMin": _fmt(float(mg.min())),
        "MeasuredGainMax": _fmt(float(mg.max())),
        "MeasuredGainPositive": int((mg > 0).sum()),
        "PermutedGain": _fmt(float(pg.mean())),
        "PermutedGainMin": _fmt(float(pg.min())),
        "PermutedGainMax": _fmt(float(pg.max())),
        "PermutedGainPositive": int((pg > 0).sum()),
        # How many blocks clear the two reproduction conditions on their own
        # interval, which is the per-block reading the prose leads with.
        "BlocksMeasuredGainExcludesZero": sum(
            1 for r in rows if r["measured_gain_lo"] > 0),
        "BlocksPermutedGainIncludesZero": sum(
            1 for r in rows if r["permuted_gain_lo"] <= 0 <= r["permuted_gain_hi"]),
        "BlocksCOneExcludesZero": sum(1 for r in rows if r["c1_lo"] > 0),
        # The independence caveat, regenerable rather than remembered.
        "JaccardMedian": f"{overlap_kiba[0]:.3f}",
        "JaccardMin": f"{overlap_kiba[1]:.3f}",
        "JaccardMax": f"{overlap_kiba[2]:.3f}",
        "BindingJaccardMedian": f"{overlap_bdb[0]:.4f}",
        "BindingJaccardMax": f"{overlap_bdb[2]:.4f}",
        "BindingJaccardPairs": overlap_bdb[3],
        "BindingJaccardZeroPairs": overlap_bdb[4],
        "BindingFamilies": len(panel["bindingdb_c1_families"]),
        # Budgets differ per block because the fraction is fixed, not the
        # budget; a single value would be a number with no block behind it.
        "BudgetMin": int(min(r["budget"] for r in rows)),
        "BudgetMax": int(max(r["budget"] for r in rows)),
    }
    lines = ["% Generated by scripts/second_dataset_tables.py; do not edit."]
    for name, value in values.items():
        lines.append(f"\\newcommand{{\\{PREFIX}{name}}}{{{value}}}")
    return "\n".join(lines) + "\n", values


def main() -> int:
    panel_path = CELLS / "panel.json"
    if not panel_path.exists():
        raise SystemExit(f"{panel_path} not found; run scripts/run_kiba_c1.py")
    panel = json.loads(panel_path.read_text(encoding="utf-8"))

    pairs = load_blocks(panel)
    if not pairs:
        raise SystemExit("no block has both conditions yet")

    rows = []
    for block, reports in pairs:
        check_pair(block, reports)
        e = effects(reports)
        c1_mean, c1_lo, c1_hi = _interval(e["c1"])
        mg_mean, mg_lo, mg_hi = _interval(e["measured_gain"])
        pg_mean, pg_lo, pg_hi = _interval(e["permuted_gain"])
        rows.append({
            "label": block["label"], "n": block["n"], "rho": block["rho"],
            "budget": reports["measured"]["budget"],
            "n_targets": len(e["targets"]),
            "st": float(e["st"].mean()), "mm": float(e["mm"].mean()),
            "pp": float(e["pp"].mean()),
            "c1": c1_mean, "c1_lo": c1_lo, "c1_hi": c1_hi,
            "measured_gain": mg_mean,
            "measured_gain_lo": mg_lo, "measured_gain_hi": mg_hi,
            "permuted_gain": pg_mean,
            "permuted_gain_lo": pg_lo, "permuted_gain_hi": pg_hi,
        })

    kiba_paths = [ROOT / b["block_csv"] for b, _ in pairs]
    overlap_kiba = compound_overlap(kiba_paths)
    bdb = bindingdb_c1_block_paths(panel)
    med, lo, hi, n = compound_overlap_clean(bdb)
    overlap_bdb = (med, lo, hi, n, zero_pairs(bdb))

    GEN.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.write_text(table(rows), encoding="utf-8")
    text, values = macros(rows, panel, overlap_kiba, overlap_bdb)
    OUT_MACROS.write_text(text, encoding="utf-8")

    width = max(len(r["label"]) for r in rows)
    print(f"{'block':{width}}  {'n':>4} {'rho':>6} {'ST':>6} {'MM':>6} "
          f"{'PP':>6} {'MM-PP':>7}  95% CI")
    for r in rows:
        print(f"{r['label']:{width}}  {r['n']:4d} {r['rho']:+.3f} "
              f"{r['st']*PP:6.1f} {r['mm']*PP:6.1f} {r['pp']*PP:6.1f} "
              f"{r['c1']:+7.2f}  {_ci(r['c1_lo'], r['c1_hi'])}")
    print(f"\nwrote {OUT_TABLE.relative_to(ROOT)} ({len(rows)} rows)")
    print(f"wrote {OUT_MACROS.relative_to(ROOT)} ({len(values)} macros)")
    return 0


def compound_overlap_clean(paths):
    """Overlap for BindingDB, measured on the block each campaign actually saw."""
    sets = []
    for path in paths:
        frame = pd.read_csv(path)
        targets = [c for c in frame.columns if c != "smiles"]
        clean, _ = drop_censored(frame, targets, verbose=False)
        sets.append(set(clean.smiles))
    return _jaccard(sets)


def zero_pairs(paths):
    sets = []
    for path in paths:
        frame = pd.read_csv(path)
        targets = [c for c in frame.columns if c != "smiles"]
        clean, _ = drop_censored(frame, targets, verbose=False)
        sets.append(set(clean.smiles))
    return sum(1 for a, b in itertools.combinations(sets, 2) if not (a & b))


if __name__ == "__main__":
    raise SystemExit(main())
