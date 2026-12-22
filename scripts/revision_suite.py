"""Paired replay across the six study blocks and four external sensitivity blocks."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import json
from pathlib import Path
from revision_endpoints import endpoints
import numpy as np
import pandas as pd
from dense_block_campaign import FAMILIES
from dense_block_h1 import build_block, drop_censored
from revision_probe import probe, fingerprint_matrix, tanimoto_gram
import revision_stats

MAIN = "cyp dpp hdac jak mmp pi3k".split()
EXTRA = "abc cathepsin fgfr sstr".split()


def metrics(run, truth):
    result = {}
    def record(name, cell):
        idx = cell["selected"]
        result[name] = cell["hits_top10"]
        result[name+"_best"] = float(truth[idx].max())
        result[name+"_history"] = cell["historical_fraction"]
        for k in (5, 20):
            top = np.argsort(-truth, kind="stable")[:k]
            result[name+f"_r{k}"] = len(set(idx).intersection(top))/k
    for arm, data in run["arms"].items():
        for scale in ("native", "sd_x0.5", "sd_x2"):
            for rule, cell in data[scale].items():
                record(f"{arm}_{scale}_{rule}", cell)
    for r, data in run["coupling_intervention"].items():
        record("rho"+r, data["native"]["ei"])
    return result


def replay(frame, targets, seeds):
    x = fingerprint_matrix(frame.smiles.tolist())
    k = tanimoto_gram(x, x)
    y = frame[targets].to_numpy(float)
    rows = []
    for j in range(4):
        for seed in seeds:
            for design in ("uniform", "preferential"):
                run = probe(k, y, j, 8, 12, 10, seed, design=design)
                rows.append(dict(target=targets[j], seed=seed, design=design,
                                 **metrics(run, y[:, j])))
    return pd.DataFrame(rows)


def synthetic():
    # y0 and each auxiliary are unit variance in the generating distribution.
    # Hold structural variance fixed as the shared feature loading varies.
    rows = []
    for seed in range(24):
        rng = np.random.default_rng(seed+500)
        x = rng.normal(size=(128, 12))
        k = x @ x.T / 12
        z, eps = x[:, :4], rng.normal(size=(128, 4))
        for strength in (.25, .75):
            for corr in (-.8, 0., .8):
                f = z.copy()
                f[:, 1:] = corr*z[:, :1]+np.sqrt(1-corr**2)*z[:, 1:]
                y = np.sqrt(strength)*f + np.sqrt(1-strength)*eps
                run = probe(k, y, 0, 8, 12, 10, seed)
                rows.append(dict(seed=seed, strength=strength, loading=corr,
                                 **metrics(run, y[:, 0])))
    return pd.DataFrame(rows)


def main():
    def archive_progress(done):
        print("::orx:: " + json.dumps(dict(phase="archive", step=done,
              of=len(MAIN), unit="families")), flush=True)
    archive_progress(0)
    revision_stats.main()
    for q in ("q0","q1"):
        deltas = []
        for family in MAIN:
            pair = []
            for design in ("uniform","pref1"):
                cell = revision_stats.load_cell(family, design, q)
                pair.append(revision_stats.gain(cell,"basis","recall") -
                            revision_stats.gain(cell,"basis_chem","recall"))
            deltas.append(pair[1]-pair[0])
        print("Rank-matched chemistry interaction", q, revision_stats.summary(deltas))
    output = Path("results/revision")
    output.mkdir(parents=True, exist_ok=True)
    archived = endpoints()
    families = set(archived.index.get_level_values("family"))
    if families != set(MAIN):
        raise ValueError(f"Unexpected archive families: {sorted(families)}")
    archived.to_csv(output/"endpoints.csv")
    archive_progress(len(families))
    frames = []
    for i, family in enumerate(MAIN+EXTRA, 1):
        block, _ = build_block(FAMILIES[family])
        targets = list(FAMILIES[family].values())
        frame, _ = drop_censored(block, targets, verbose=False)
        print(f"{family} filtered n={len(frame)}")
        if len(frame) < 40:
            if family in MAIN:
                raise ValueError(family)
            continue
        data = replay(frame, targets, range(8))
        data["family"] = family
        frames.append(data)
        score = data.query("design=='uniform'").measured_shared_native_ei.mean()
        print("::orx:: "+json.dumps(dict(phase="replay", step=i, of=10,
              m={"hits":score})), flush=True)
        print("::orx:: "+json.dumps(dict(row="blocks", m=dict(family=family,hits=score))))
        print(family, score)
    all_rows = pd.concat(frames)
    all_rows.to_csv(output/"replay.csv", index=False)
    for group in (MAIN, EXTRA):
        table = all_rows[all_rows.family.isin(group)].groupby(["family","design"]).mean(numeric_only=True)
        print(group, table.groupby("design").mean().T.to_string())
    print('::orx:: {"phase":"synthetic","step":0,"of":1}')
    sim = synthetic()
    sim.to_csv(output/"synthetic.csv", index=False)
    print(sim.groupby(["strength","loading"])[[c for c in sim if c.endswith("native_ei")]].mean().to_string())
    print('::orx:: {"phase":"synthetic","step":1,"of":1}')


if __name__ == "__main__":
    main()
