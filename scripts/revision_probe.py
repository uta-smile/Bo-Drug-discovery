"""Paired C3/C4 revision probe on a real dense BindingDB block.

Default is a small retrospective CPU pilot. All arms use identical primary
observations, auxiliary assay locations, candidate pool, and tie breaks.
Candidate outcomes are used only to score the selections. This is a diagnostic
replay, not an adaptive campaign or a family-level significance test.

python scripts/revision_probe.py
python scripts/revision_probe.py --family dpp --pool 300 --history 25 --observed 30 --seeds 0 1 2 --out results/revision_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from molbo.acquisition import acquisition_scores
from molbo.surrogate import CoregionalisedGP, fingerprint_matrix, tanimoto_gram

BLOCKS = {
    "abc": "block_abcb11-abcc2-abcc3-abcc4.csv",
    "cathepsin": "block_ctsb-ctsk-ctsl-ctss.csv",
    "cyp": "block_cyp2c19-cyp2c9-cyp2d6-cyp3a4.csv",
    "dpp": "block_dpp4-dpp7-dpp8-dpp9.csv",
}
ACQUISITIONS = ("ei", "ucb", "pi", "greedy", "threshold")


def sample_block(path: Path, pool: int, seed: int):
    frame = pd.read_csv(path).dropna().reset_index(drop=True)
    targets = [c for c in frame if c != "smiles"]
    if len(targets) != 4:
        raise ValueError("expected four assay columns")
    if len(frame) < pool:
        raise ValueError(f"pool {pool} exceeds {len(frame)} complete rows")
    # Random subsampling precedes all response permutations; no outcome is
    # used to choose the pool. Sort to retain deterministic source row order.
    chosen = np.sort(np.random.default_rng(seed).choice(len(frame), pool, replace=False))
    frame = frame.iloc[chosen].reset_index(drop=True)
    return frame, targets, chosen


def score_batch(mu, sd, obs_y, candidates, truth, history, batch, jitter):
    """Compare policies from a fixed posterior and a fixed candidate set."""
    top = set(np.argsort(-truth, kind="stable")[:10].tolist())
    best = float(np.max(obs_y))
    coverage = np.isin(candidates, history).mean()
    out = {}
    for acq in ACQUISITIONS:
        scores = acquisition_scores("pi" if acq=="threshold" else acq, mu, sd,
                                    best=np.quantile(obs_y, .8) if acq=="threshold" else best,
                                    rng=np.random.default_rng(0))
        picked = candidates[np.argsort(-(scores + jitter))[:batch]]
        out[acq] = {
            "selected": picked.tolist(),
            "hits_top10": len(top.intersection(picked.tolist())),
            "mean_activity": float(truth[picked].mean()),
            "historical_fraction": float(np.isin(picked, history).mean()),
            "historical_selection_ratio": float(np.isin(picked, history).mean() / coverage) if coverage else None,
        }
    return out


def probe(K, vals, target: int, history: int, observed: int, batch: int,
          seed: int, rho_grid=(-0.5, 0.0, 0.5, 0.9), design="uniform"):
    n, tasks = vals.shape
    if tasks != 4 or observed + batch > n or history * 3 > n:
        raise ValueError("invalid observation, history or batch size")
    rng = np.random.default_rng(seed)
    obs = np.sort(rng.choice(n, observed, replace=False))
    others = [j for j in range(tasks) if j != target]
    if design not in ("uniform", "preferential"):
        raise ValueError(design)
    # Matched random keys. Select disjoint assay locations without using
    # primary labels. Preferential selection is a retrospective stress test.
    available = np.ones(n, dtype=bool)
    aux_idx = []
    for j in others:
        key = rng.gumbel(size=n)
        if design == "preferential":
            key += (vals[:, j]-vals[:, j].mean()) / max(vals[:, j].std(), 1e-9)
        key[~available] = -np.inf
        take = np.argsort(-key)[:history]
        available[take] = False
        aux_idx.append(take)
    hist = np.concatenate(aux_idx)
    measured = [vals[i, j].copy() for i, j in zip(aux_idx, others)]
    permuted = [rng.permutation(y) for y in measured]
    for a, b in zip(measured, permuted):
        np.testing.assert_array_equal(np.sort(a), np.sort(b))
    idx = [obs] + aux_idx
    candidates = np.setdiff1d(np.arange(n), obs)
    jitter = 1e-12 * rng.standard_normal(len(candidates))
    responses = {"measured": measured, "permuted": permuted}
    output = {"target": target, "seed": seed, "observed": obs.tolist(),
              "history": [i.tolist() for i in aux_idx], "arms": {},
              "coupling_intervention": {}}
    y0 = vals[obs, target]
    for label, auxiliary in responses.items():
        y = [y0] + auxiliary
        for structure in ("shared", "free"):
            grid = tuple(r for r in rho_grid if structure == "free" or r >= 0)
            gp = CoregionalisedGP(rho_grid=grid, structure=structure,
                                  passes=1).fit_gram(K, idx, y)
            mu, sd = gp.predict_gram(K, candidates, True)
            key = f"{label}_{structure}"
            output["arms"][key] = {
                "parameters": gp.parameter_snapshot(),
                "posterior_mean_sd": [float(mu.mean()), float(sd.mean())],
                "native": score_batch(mu, sd, y0, candidates, vals[:, target],
                                      hist, batch, jitter),
            }
            # C3: change only uncertainty supplied to acquisition. Mean,
            # observed responses, incumbent, and candidate pool stay fixed.
            for factor in (0.5, 2.0):
                output["arms"][key][f"sd_x{factor:g}"] = score_batch(
                    mu, factor * sd, y0, candidates, vals[:, target],
                    hist, batch, jitter)
            if structure == "shared" and label == "measured":
                # Pin the nuisance likelihood parameters from one donor fit.
                # All coupling arms have exactly the same observed responses.
                snap = gp.parameter_snapshot()
                for rho in (0.0, 0.5, 0.9):
                    locked = CoregionalisedGP(
                        rho_grid=(rho,), eta_grid=(snap["eta"],),
                        fixed_scale=snap["signal_variance"]
                    ).fit_gram(K, idx, y)
                    lm, ls = locked.predict_gram(K, candidates, True)
                    output["coupling_intervention"][str(rho)] = {
                        "parameters": locked.parameter_snapshot(),
                        "native": score_batch(lm, ls, y0, candidates,
                                              vals[:, target], hist, batch, jitter),
                    }
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=BLOCKS, default="abc")
    p.add_argument("--pool", type=int, default=96)
    p.add_argument("--history", type=int, default=8, help="locations per auxiliary assay")
    p.add_argument("--observed", type=int, default=12)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--target", type=int, default=0, help="zero-based assay column")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", type=Path, default=ROOT / "results" / "revision_probe.json")
    args = p.parse_args(argv)
    path = ROOT / "data" / "bindingdb" / BLOCKS[args.family]
    runs = []
    for seed in args.seeds:
        frame, targets, rows = sample_block(path, args.pool, seed)
        if not 0 <= args.target < 4:
            p.error("target must be 0..3")
        K = tanimoto_gram(fingerprint_matrix(frame.smiles.tolist()),
                          fingerprint_matrix(frame.smiles.tolist()))
        run = probe(K, frame[targets].to_numpy(float), args.target,
                    args.history, args.observed, args.batch, seed)
        run.update({"targets": targets, "source_rows": rows.tolist()})
        runs.append(run)
    result = {"design": "fixed-observation retrospective paired probe",
              "source": str(path.relative_to(ROOT)), "family": args.family,
              "pool": args.pool, "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(args.out)
    return result


if __name__ == "__main__":
    main()
