"""Does the multitask gain depend on how many auxiliary targets it reads?

    python scripts/auxiliary_count_sweep.py --families cyp dpp --workers 6
    python scripts/auxiliary_count_sweep.py --families jak --workers 6

Every campaign in the paper uses exactly three auxiliary targets, one per
non-primary column of a four-target block. Nothing tests whether the gain
depends on that number, and the number is not a property of the data: it is
what a dense four-target block happens to supply.

THE QUESTION AND WHY IT BEARS ON THE THESIS. If the gain comes from
accumulating activity information across related targets, it should grow with
the number of auxiliary assays, because each one brings its own measurements
on the same compounds. A gain that is flat in the auxiliary count, or that
saturates at one, is evidence against that reading, and it is independent of
every control the paper already runs: the permutation null, the crossed
fitting-and-conditioning control and the selection control all hold the count
at three. It is also the question a practitioner asks first, which is how many
related assays are needed before pooling is worth doing.

WHAT IS HELD FIXED, AND THE CONFOUND NOBODY CAN AVOID. The history is held
constant *per auxiliary target*, so k auxiliaries bring k times the
measurements. That is deliberate and it is not the only option, but the
alternative is not a cleaner experiment:

    total measurements = auxiliary count x measurements per target

so with a block of four targets the count cannot be varied while holding both
quantities fixed. Every version of this experiment confounds the count with
something. Holding per-target fixed, as here, varies the count together with
the total volume of auxiliary information, and holds per-target coverage
constant. Holding the total fixed instead varies the count against per-target
coverage, concentrating the whole history on fewer targets -- 150 of mmp's 248
compounds on a single target at k=1, a coverage of 60%.

This design takes the first because the paper has already measured per-target
coverage as influential; it is a rung of the gain decomposition. Varying the
count against a quantity we have ourselves demonstrated moves the result would
confound the answer with a known effect, where varying it against total volume
confounds it with exactly the quantity the transfer hypothesis names as the
driver. ``--total-history`` runs the other design as a bounded secondary.

WHICH AUXILIARIES. All of them, every subset. There are three non-primary
columns, so the non-empty subsets number C(3,1) + C(3,2) + C(3,3) = 7, and the
sweep runs all seven rather than choosing. Coupling varies sharply inside a
block -- DPP spans -0.04 to 0.81 across its six pairs -- so any rule for
picking which auxiliary to drop would decide the answer, and no rule can be
shown not to have picked the flattering one. Enumerating removes the choice
instead of defending it. It also records each subset's own coupling, which is
what makes the reconciliation test below possible without a second experiment.

THE FALSIFICATION CONDITION, FIXED BEFORE ANY NUMBER EXISTS. Let g(k) be the
mean over families of the ``mt`` minus ``stl`` Recall@10 gain at auxiliary
count k, averaged over the subsets of that size. The transfer reading predicts
g increases in k. It is contradicted if the paired per-family difference
g(3) - g(1) has a 95% interval containing zero *and* a point estimate below
2.0 Recall@10 points, which is under a fifth of the +10.60 total gain: if
tripling the auxiliary assays buys less than a fifth of the gain, nothing is
accumulating across targets in a sense anyone would act on.

Saturation is tested separately. If g(2) - g(1) excludes zero and g(3) - g(2)
does not, the gain saturates at two auxiliaries, whichever way the first test
falls.

BOTH BRANCHES OF THE RECONCILIATION, ALSO FIXED IN ADVANCE. A flat g sits in
tension with the paper's dose-response result, where the gain rises with
measured target relatedness. Stratifying the k=1 cells by that single pair's
coupling separates the two readings, and both outcomes are reportable:

(i)  The most-coupled single auxiliary recovers most of g(3) and the least
     -coupled recovers much less. Quality dominates count, the relatedness
     slope stands untouched, and the practitioner's answer is that one
     well-chosen assay is most of the benefit.

(ii) Even the least-coupled single auxiliary recovers nearly all of g(3). The
     gain is then insensitive to both the number and the relatedness of the
     auxiliaries, which is evidence against the transfer reading and collides
     with the dose-response result rather than explaining it.

Neither branch is the expected one. They are written here together so that
whichever arrives cannot afterwards be presented as the prediction.

INFERENCE. The statistical unit is the protein family, n=7, so the two-sided
signed-rank floor is 0.015625 and every p lands on it when the signs are
unanimous. Effect sizes and intervals are the evidence; a p on its floor
reports unanimity and nothing about magnitude.

WHAT THIS DOES NOT EDIT. ``scripts/dense_block_campaign.py`` is hashed into
every crossed checkpoint's ``code_hash``, so changing it to add a subset flag
would invalidate all 952 artefacts. This imports the pieces instead and leaves
that file untouched.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from molbo.surrogate import fingerprint_matrix, tanimoto_gram  # noqa: E402
from dense_block_h1 import build_block, drop_censored  # noqa: E402
from dense_block_campaign import (FAMILIES, draw_history,  # noqa: E402
                                  run_campaign)

OUT = Path(os.environ.get("AUXCOUNT_OUT")
           or (ROOT / "results" / "auxiliary_count_v1"))
# Same budgets as the crossed control, so the two are read on one scale.
BUDGETS = {"cathepsin": (37, 55), "jak": (200, 300), "cyp": (74, 111),
           "dpp": (66, 99), "hdac": (83, 125), "mmp": (55, 82),
           "pi3k": (130, 195)}
# Cathepsin's clean pool is 167 compounds, so 50 per auxiliary target would
# put 90% of the library in the history. The number is a property of the
# family, not a constant.
HISTORY = {"cathepsin": 20}
HISTORY_DEFAULT = 50
ARMS = ("stl", "mt")
VERSION = "auxcount-v1"


def rank_corr(a, b):
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return None
    return float(spearmanr(a, b).statistic)


def family_pool(family: str):
    """The block, its targets and the Tanimoto gram, as every other script."""
    mapping = FAMILIES[family]
    block, _ = build_block(mapping)
    targets = list(mapping.values())
    block, _ = drop_censored(block, targets, pile_frac=0.02, verbose=False)
    vals = block[targets].to_numpy(float)
    X = fingerprint_matrix(block.smiles.tolist())
    return vals, targets, tanimoto_gram(X, X)


def run_cell(family: str, ti: int, repeat: int, *, seed: int,
             total_history: bool) -> dict:
    """Every auxiliary subset for one (family, primary target, repeat).

    ``stl`` is run once rather than once per subset. It reads no auxiliary
    value, so the subset cannot reach it; that is asserted here against a
    second run under a different subset rather than assumed, because the
    whole sweep is a comparison of arms that differ only in what auxiliary
    data they see.
    """
    vals, targets, K = family_pool(family)
    budgets = BUDGETS[family]
    per_target = HISTORY.get(family, HISTORY_DEFAULT)
    y = vals[:, ti]
    others = [j for j in range(len(targets)) if j != ti]
    top = np.argsort(y)[-10:]
    run_seed = seed + 1009 * repeat + 97 * ti
    started = time.perf_counter()

    subsets = [s for n in (1, 2, 3)
               for s in itertools.combinations(others, n)]
    out: dict[str, dict] = {}
    stl_recall = None
    stl_probe = None
    for subset in subsets:
        k = len(subset)
        # Per-target design: k auxiliaries bring k x per_target rows.
        # Total design: the same total however many targets carry it.
        h = (max(1, (per_target * len(others)) // k) if total_history
             else per_target)
        if h * k >= len(vals):
            raise SystemExit(
                f"{family} k={k}: {h * k} history rows in a pool of "
                f"{len(vals)}; the history would cover the library")
        hist = draw_history(K, y, h * k, np.random.default_rng(run_seed),
                            cluster_frac=0.0, exclude_top=False, k=10)
        aux_idx = [hist[a * h:(a + 1) * h] for a in range(k)]
        aux_val = [vals[aux_idx[a], subset[a]] for a in range(k)]
        label = "".join(str(j) for j in subset)
        cell: dict = {"auxiliary_columns": list(subset),
                      "auxiliary_targets": [targets[j] for j in subset],
                      "n_auxiliary": k, "history_per_target": h,
                      "history_rows": h * k,
                      # Coupling of each auxiliary to the primary, on the
                      # pool. This is what the k=1 stratification reads.
                      "coupling": [rank_corr(vals[:, j], y) for j in subset]}
        for arm in ARMS:
            if arm == "stl" and stl_recall is not None:
                continue
            values, idx = run_campaign(
                K, y, aux_idx, aux_val, arm=arm, budget=max(budgets), batch=5,
                n_init=10, k=10, acquisition="ei",
                rng=np.random.default_rng(run_seed + 7))
            recall = {str(b): float(np.isin(idx[:b], top).sum() / 10)
                      for b in budgets}
            if arm == "stl":
                stl_recall, stl_probe = recall, (label, idx.copy())
            else:
                cell["mt"] = {"recall": recall}
        out[label] = cell

    # The internal control, in the paper's value-free idiom: an arm that reads
    # no auxiliary value must not move when the auxiliary set changes.
    probe_label = [s for s in subsets if len(s) == 1][0]
    h = (per_target * len(others) if total_history else per_target)
    hist = draw_history(K, y, h, np.random.default_rng(run_seed),
                        cluster_frac=0.0, exclude_top=False, k=10)
    again, idx2 = run_campaign(
        K, y, [hist], [vals[hist, probe_label[0]]], arm="stl",
        budget=max(budgets), batch=5, n_init=10, k=10, acquisition="ei",
        rng=np.random.default_rng(run_seed + 7))
    drift = {str(b): abs(float(np.isin(idx2[:b], top).sum() / 10)
                         - stl_recall[str(b)]) for b in budgets}
    if max(drift.values()) != 0.0:
        raise SystemExit(
            f"{family} {targets[ti]} r{repeat:02d}: stl moved by "
            f"{max(drift.values())} when only the auxiliary subset changed; "
            "the baseline is not value-free and no gain here is a gain")

    return {"version": VERSION, "family": family, "target": targets[ti],
            "target_index": ti, "repeat": repeat, "seed": run_seed,
            "budgets": list(budgets), "n_pool": int(len(vals)),
            "design": "total" if total_history else "per_target",
            "history_per_target_at_k3": per_target,
            "stl": {"recall": stl_recall},
            "stl_invariance_max_drift": max(drift.values()),
            "subsets": out, "seconds": time.perf_counter() - started}


def already_done(families, seed: int, total_history: bool) -> set:
    """Cells on disk that this invocation would reproduce exactly.

    Existence is not enough. A checkpoint is reused only when the settings
    recorded inside it are the ones this run would use, so a sweep resumed
    after a change of seed, budget, history table or generator version
    recomputes instead of stitching two designs into one result. The seed is
    checked as the derived per-cell value rather than the base, which is what
    actually drove the draw.
    """
    stage = "total" if total_history else "full"
    done = set()
    for family in families:
        d = OUT / stage / family
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue  # a cell killed mid-write; recompute it
            ti, repeat = int(doc["target_index"]), int(doc["repeat"])
            want = {"version": VERSION,
                    "seed": seed + 1009 * repeat + 97 * ti,
                    "budgets": list(BUDGETS[family]),
                    "design": stage if stage == "total" else "per_target",
                    "history_per_target_at_k3":
                        HISTORY.get(family, HISTORY_DEFAULT)}
            if all(doc.get(k) == v for k, v in want.items()):
                done.add((family, ti, repeat))
    return done


def _task(args):
    family, ti, repeat, seed, total_history = args
    doc = run_cell(family, ti, repeat, seed=seed, total_history=total_history)
    name = f"{doc['target']}_r{repeat:02d}.json"
    path = OUT / ("total" if total_history else "full") / family / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return family, doc["target"], repeat, doc["seconds"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families", nargs="+", default=sorted(BUDGETS),
                   choices=sorted(BUDGETS))
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--fresh", action="store_true",
                   help="recompute every cell, ignoring checkpoints on disk")
    p.add_argument("--total-history", action="store_true",
                   help="the secondary design: hold total history fixed, "
                        "which trades auxiliary count against per-target "
                        "coverage (60%% of mmp's pool on one target at k=1)")
    a = p.parse_args()

    jobs = [(f, ti, r, a.seed, a.total_history)
            for f in a.families
            for ti in range(4)
            for r in range(a.repeats)]
    print(f"{len(jobs)} cells over {len(a.families)} families "
          f"({', '.join(a.families)}), {a.workers} workers, "
          f"design {'total' if a.total_history else 'per_target'}")
    if not a.fresh:
        done = already_done(a.families, a.seed, a.total_history)
        before = len(jobs)
        jobs = [j for j in jobs if (j[0], j[1], j[2]) not in done]
        if before != len(jobs):
            print(f"reusing {before - len(jobs)} cells already on disk under "
                  f"these settings, computing {len(jobs)}; --fresh to "
                  "recompute every cell")
    if not jobs:
        print("every cell is already on disk under these settings")
        return 0
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(_task, j) for j in jobs]
        for fut in as_completed(futures):
            family, target, repeat, secs = fut.result()
            done += 1
            print(f"{done}/{len(jobs)}: {family} {target} r{repeat:02d} "
                  f"{secs:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
