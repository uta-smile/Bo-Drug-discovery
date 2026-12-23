"""Did EI's double-precision underflow ever change a selection?

    python scripts/ei_underflow_probe.py --family cathepsin --budget 37
    python scripts/ei_underflow_probe.py --family mmp --budget 55 \
        --verify results/win_mmp_b55.json

Reviewer 3's sharpest version of "the gain is an EI artefact" is numerical
rather than statistical: ``expected_improvement`` evaluates
``(mu - best - xi) * Phi(z) + sd * phi(z)``, which underflows to exactly 0.0
once ``z`` falls below about -6. A confident GP late in a campaign puts most of
the library there, and every candidate then scores 0.0, so the batch is settled
by the tie-break jitter in ``select_batch`` rather than by the model. If the
multi-task arm's advantage came from that, the gain would be an artefact of
double precision and not of the surrogate.

``logei`` answers the question end to end, because
:func:`molbo.acquisition.log_expected_improvement` is a strictly increasing
function of EI and so ranks candidates identically wherever EI is
representable. A bit-identical campaign under the two rules is therefore
consistent with two different worlds:

(i)  EI never underflowed, so there was nothing for ``logei`` to repair and the
     comparison says nothing about underflow; or
(ii) EI underflowed for a large share of candidates but never inside the top-q
     boundary, so the batch was identical anyway.

Only (ii) makes the ``logei`` result evidence. This script separates them by
instrumenting the selection loop itself. Per acquisition round it records how
many eligible candidates scored exactly 0.0 under EI, how many scored strictly
positive, whether any *selected* compound scored 0.0, and whether the top-q
boundary fell inside the tied-zero block -- the one configuration in which the
jitter, rather than the surrogate, picks the batch.

It also re-scores the same posterior with ``logei`` in the same round and
compares the two top-q sets directly. That is a within-round check on the exact
campaigns the artefacts report, so it does not depend on a second sweep
finishing.

The random streams mirror ``dense_block_campaign.main`` exactly -- history from
``default_rng(seed + 1009*r + 97*ti)``, then a fresh generator of the same seed
per arm -- so these are the stored campaigns and not lookalikes. ``--verify``
checks that claim against a stored artefact before any of the numbers below are
believed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import dense_block_campaign as dbc  # noqa: E402
from dense_block_h1 import build_block, drop_censored, nanomolar_potency  # noqa: E402
from molbo.acquisition import log_expected_improvement  # noqa: E402
from molbo.metrics import auc_top_k  # noqa: E402
from molbo.surrogate import fingerprint_matrix, tanimoto_gram  # noqa: E402

SOURCE = "data/cache/tdc/bindingdb_ic50.csv"


def load_block(family: str, source: str, pile_frac: float):
    """The campaign's own block, cut the campaign's own way."""
    families = {**dbc.FAMILIES, **dbc.PANEL_FAMILIES}
    if family not in families:
        raise SystemExit(f"unknown family {family!r}")
    mapping = families[family]
    block, _ = build_block(mapping, source=Path(source),
                           potency=nanomolar_potency)
    targets = [t for t in mapping.values() if t in block.columns]
    block, _ = drop_censored(block, targets, pile_frac=pile_frac, verbose=False)
    K = tanimoto_gram(*(2 * (fingerprint_matrix(block.smiles.tolist()),)))
    return K, block[targets].to_numpy(float), targets


def round_record(ev, y, k, batch, budget) -> dict | None:
    """One selection round, from the trace event. ``None`` before a model ran."""
    acq = ev["acq"]
    if acq is None:            # the initial design: no acquisition was scored
        return None
    acq = np.asarray(acq, dtype=np.float64)
    cand = np.asarray(ev["eligible"], dtype=np.intp)
    obs = np.asarray(ev["observed"], dtype=np.intp)
    take = min(batch, budget - int(ev["n_observed"]))

    n_zero = int((acq == 0.0).sum())
    n_pos = int((acq > 0.0).sum())
    n_neg = int((acq < 0.0).sum())

    # Position of each selected compound within `cand`, so its score is
    # readable. `cand` comes from `np.flatnonzero`/`np.setdiff1d` and is
    # therefore sorted, which is what `searchsorted` needs.
    sel = np.asarray(ev["selected"], dtype=np.intp)
    pos = np.searchsorted(cand, sel)
    if not np.array_equal(cand[pos], sel):
        raise AssertionError("selected compounds are not a subset of `eligible`")
    sel_scores = acq[pos]

    # EI is non-negative, so the zeros are the minimum. A batch takes every
    # strictly positive score first and then fills from the tied zeros; the
    # boundary is *inside* that tied block only when the positives run out and
    # the zeros outnumber the slots left. Exactly exhausting the zeros is not
    # an arbitrary choice and does not count.
    slots_left = take - n_pos
    boundary_in_zeros = bool(n_pos < take and n_zero > slots_left)

    # The same posterior re-scored with the stable log form. logEI is strictly
    # increasing in EI wherever EI is representable, so a disagreement here is
    # exactly a round in which underflow changed the batch.
    mu = np.asarray(ev["mu"], dtype=np.float64)
    sd = np.asarray(ev["sd"], dtype=np.float64)
    lei = log_expected_improvement(mu, sd, float(y[obs].max()))
    ei_top = set(np.argsort(-acq, kind="stable")[:take].tolist())
    lei_top = set(np.argsort(-lei, kind="stable")[:take].tolist())

    return {
        "round": int(ev["round"]), "n_eligible": int(len(cand)),
        "take": int(take), "n_zero": n_zero, "n_pos": n_pos, "n_neg": n_neg,
        "frac_zero": n_zero / len(cand),
        "n_selected_zero": int((sel_scores == 0.0).sum()),
        "boundary_in_zeros": boundary_in_zeros,
        "logei_topq_agrees": bool(ei_top == lei_top),
        "logei_topq_overlap": len(ei_top & lei_top),
    }


def run_cell(K, vals, targets, *, budget, batch, n_init, k, history, repeats,
             seed, arms, exclude_top) -> dict:
    """Every campaign of one cell, traced. Mirrors ``dense_block_campaign.main``."""
    per_arm = {a: {"auc": [], "recall": [], "rounds": []} for a in arms}
    for ti in range(len(targets)):
        y = vals[:, ti]
        others = [j for j in range(len(targets)) if j != ti]
        true_top = set(np.argsort(y)[-k:].tolist())
        for r in range(repeats):
            g = np.random.default_rng(seed + 1009 * r + 97 * ti)
            hist = dbc.draw_history(K, y, history * len(others), g,
                                    cluster_frac=0.0, exclude_top=exclude_top,
                                    k=k, prefer=None, prefer_alpha=0.0)
            aux_idx = [hist[a * history:(a + 1) * history]
                       for a in range(len(others))]
            aux_val = [vals[aux_idx[a], others[a]] for a in range(len(others))]
            for arm in arms:
                rows: list[dict] = []

                def cb(ev, _rows=rows, _y=y):
                    rec = round_record(ev, _y, k, batch, budget)
                    if rec is not None:
                        _rows.append(rec)

                seq, idx = dbc.run_campaign(
                    K, y, aux_idx, aux_val, arm=arm, budget=budget,
                    batch=batch, n_init=n_init, k=k, acquisition="ei",
                    rng=np.random.default_rng(seed + 1009 * r + 97 * ti),
                    trace=cb)
                per_arm[arm]["auc"].append(float(auc_top_k(seq.tolist(), k=k)))
                per_arm[arm]["recall"].append(
                    len(true_top & set(idx.tolist())) / k)
                per_arm[arm]["rounds"].extend(rows)
        print(f"    {targets[ti]} done", flush=True)
    return per_arm


def summarise(rows: list[dict]) -> dict:
    fz = np.array([r["frac_zero"] for r in rows], dtype=float)
    npos = np.array([r["n_pos"] for r in rows], dtype=float)
    return {
        "n_rounds": len(rows),
        "frac_zero_mean": float(fz.mean()),
        "frac_zero_max": float(fz.max()),
        "rounds_with_any_zero": int(sum(r["n_zero"] > 0 for r in rows)),
        "rounds_all_zero": int(sum(r["n_zero"] == r["n_eligible"] for r in rows)),
        "n_positive_min": int(npos.min()),
        "take_max": int(max(r["take"] for r in rows)),
        "rounds_selected_zero": int(sum(r["n_selected_zero"] > 0 for r in rows)),
        "selected_zero_total": int(sum(r["n_selected_zero"] for r in rows)),
        "rounds_boundary_in_zeros": int(sum(r["boundary_in_zeros"] for r in rows)),
        "rounds_logei_disagrees": int(sum(not r["logei_topq_agrees"] for r in rows)),
        "negative_scores_total": int(sum(r["n_neg"] for r in rows)),
    }


def verify(path: Path, per_arm: dict) -> dict:
    """Largest elementwise gap against a stored artefact. 0.0 means these ARE it."""
    art = json.loads(path.read_text(encoding="utf-8"))
    out = {"artefact": str(path).replace("\\", "/"), "compared": []}
    worst = 0.0
    for arm, got in per_arm.items():
        stored = art.get("arms", {}).get(arm)
        if stored is None:
            continue
        for key in ("auc", "recall"):
            a = np.asarray(stored[key], dtype=float)
            b = np.asarray(got[key], dtype=float)
            if a.shape != b.shape:
                out["compared"].append({"arm": arm, "metric": key,
                                        "error": f"{a.shape} vs {b.shape}"})
                worst = float("inf")
                continue
            d = float(np.max(np.abs(a - b)))
            worst = max(worst, d)
            out["compared"].append({"arm": arm, "metric": key, "n": int(a.size),
                                    "max_abs_difference": d})
    out["max_abs_difference"] = worst
    out["reproduces"] = worst == 0.0
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="cathepsin")
    p.add_argument("--budget", type=int, default=37)
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--n-init", type=int, default=10)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--history", type=int, default=50)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pile-frac", type=float, default=0.02)
    # Same spelling and same default as dense_block_campaign, so a probe of a
    # stored cell is configured with that cell's own command line. The two
    # sweeps this has to speak to disagree on it: the acquisition scan passes
    # the flag, experiments/07_generality.sh does not.
    p.add_argument("--history-excludes-top", action="store_true")
    p.add_argument("--arms", nargs="+", default=["stl", "mt"])
    p.add_argument("--verify", type=Path, default=None,
                   help="a stored EI artefact these campaigns should reproduce")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    K, vals, targets = load_block(args.family, args.source, args.pile_frac)
    print(f"{args.family} b{args.budget}: {len(vals):,} compounds, "
          f"{len(targets)} targets, {args.repeats} repeats x {len(targets)} "
          f"held-out targets, arms {args.arms}")
    per_arm = run_cell(K, vals, targets, budget=args.budget, batch=args.batch,
                       n_init=args.n_init, k=args.k, history=args.history,
                       repeats=args.repeats, seed=args.seed, arms=args.arms,
                       exclude_top=args.history_excludes_top)

    report = {"family": args.family, "budget": args.budget, "k": args.k,
              "batch": args.batch, "n_init": args.n_init,
              "history": args.history, "repeats": args.repeats,
              "seed": args.seed, "pile_frac": args.pile_frac,
              "history_excludes_top": bool(args.history_excludes_top),
              "n_targets": len(targets), "n_pool": int(len(vals)),
              "acquisition": "ei", "arms": {}}
    for arm in args.arms:
        rows = per_arm[arm]["rounds"]
        report["arms"][arm] = {**summarise(rows),
                               "auc_mean": float(np.mean(per_arm[arm]["auc"])),
                               "recall_mean": float(np.mean(per_arm[arm]["recall"]))}
        s = report["arms"][arm]
        print(f"\n    arm {arm}: {s['n_rounds']} scored rounds")
        print(f"      EI exactly 0.0 for {s['frac_zero_mean']:.1%} of candidates "
              f"on average, max {s['frac_zero_max']:.1%} in a round")
        print(f"      rounds with at least one zero: {s['rounds_with_any_zero']}"
              f"/{s['n_rounds']}; rounds entirely zero: {s['rounds_all_zero']}")
        print(f"      fewest strictly positive candidates in any round: "
              f"{s['n_positive_min']} (batch is at most {s['take_max']})")
        print(f"      selected compounds scoring exactly 0.0: "
              f"{s['selected_zero_total']} in {s['rounds_selected_zero']} rounds")
        print(f"      rounds where the batch boundary fell inside the tied "
              f"zeros: {s['rounds_boundary_in_zeros']}")
        print(f"      rounds where logEI's top-q differs from EI's: "
              f"{s['rounds_logei_disagrees']}")

    if args.verify is not None:
        report["verification"] = verify(args.verify, per_arm)
        v = report["verification"]
        print(f"\n    verification against {v['artefact']}: "
              f"max |difference| {v['max_abs_difference']:g} -> "
              f"{'these ARE the stored campaigns' if v['reproduces'] else 'MISMATCH'}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
