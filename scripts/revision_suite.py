"""Paired replay across the study blocks and the external sensitivity blocks."""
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
from summarize_crossed_auxiliary import BASE
import revision_stats


def study_blocks(base: Path = BASE / "full") -> list[str]:
    """The families the crossed archive holds, read from it rather than named.

    These are the blocks every family-level number in this script is stated
    over, so the list has to come from the artefacts. A literal here rots the
    way a literal six did: a seventh family's checkpoints land on disk, every
    consumer that globs picks them up, and the one place holding a typed list
    silently reports a different n than the files support -- or, as happened,
    stops the run with a guard complaining that its own archive is unexpected.
    """
    families = sorted(p.name for p in base.iterdir() if p.is_dir())
    if not families:
        raise ValueError(f"{base} holds no family directories")
    return families


def sensitivity_blocks(study: list[str]) -> list[str]:
    """Registry blocks that are not study blocks, in registry order.

    Derived by difference for the same reason: promoting a block into the
    study set must remove it from the sensitivity set in one edit, not two.
    """
    return [f for f in FAMILIES if f not in set(study)]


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


# The replay protocol, named once. Every block runs these same numbers, which
# is what makes the blocks poolable at all, and the supplement states them in
# prose. Naming them here lets the table generator import the protocol it is
# describing instead of a reader checking two places and trusting that a
# literal in a call and a literal in a sentence were updated together.
HISTORY_PER_AUX = 8     # disjoint historical locations per auxiliary target
PRIMARY_OBSERVED = 12   # random primary observations in the fixed state
BATCH = 10              # compounds scored in the single replayed batch
REPLAY_SEEDS = 8        # seeds per primary rotation
MIN_POOL = 40           # below this a block cannot support the replay


def replay(frame, targets, seeds):
    x = fingerprint_matrix(frame.smiles.tolist())
    k = tanimoto_gram(x, x)
    y = frame[targets].to_numpy(float)
    rows = []
    for j in range(len(targets)):
        for seed in seeds:
            for design in ("uniform", "preferential"):
                run = probe(k, y, j, HISTORY_PER_AUX, PRIMARY_OBSERVED, BATCH,
                            seed, design=design)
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
    blocks = study_blocks()
    extra = sensitivity_blocks(blocks)

    def archive_progress(done):
        print("::orx:: " + json.dumps(dict(phase="archive", step=done,
              of=len(blocks), unit="families")), flush=True)
    archive_progress(0)
    revision_stats.main()
    # The sweep is a different artefact set from the crossed archive, so its
    # family list is read from itself. The two happen to agree today; reading
    # one through the other would hide the day they stop agreeing.
    for q in ("q0","q1"):
        deltas = []
        for family in revision_stats.sweep_families():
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
    # Not a list check against a typed constant: both sides are derived, one
    # from the archive's directories and one from the budget registry the
    # endpoint scorer walks. Disagreement means a family has checkpoints but
    # no budgets, or budgets but no checkpoints, and either makes the scored
    # table span a different set than the replay below.
    if families != set(blocks):
        raise ValueError(
            f"crossed archive holds {sorted(set(blocks))} but the scored "
            f"endpoints span {sorted(families)}; a family must have both "
            "checkpoints and an entry in BUDGETS to be a study block")
    archived.to_csv(output/"endpoints.csv")
    archive_progress(len(families))
    frames = []
    for i, family in enumerate(blocks + extra, 1):
        block, _ = build_block(FAMILIES[family])
        targets = list(FAMILIES[family].values())
        frame, _ = drop_censored(block, targets, verbose=False)
        print(f"{family} filtered n={len(frame)}")
        if len(frame) < MIN_POOL:
            if family in blocks:
                raise ValueError(family)
            continue
        data = replay(frame, targets, range(REPLAY_SEEDS))
        data["family"] = family
        frames.append(data)
        score = data.query("design=='uniform'").measured_shared_native_ei.mean()
        # len(blocks + extra), not a typed 10: the total must follow the block
        # list, or the progress a reader sees stops at the wrong place the
        # moment a block is added to either list.
        print("::orx:: "+json.dumps(dict(phase="replay", step=i, of=len(blocks + extra),
              m={"hits":score})), flush=True)
        print("::orx:: "+json.dumps(dict(row="blocks", m=dict(family=family,hits=score))))
        print(family, score)
    all_rows = pd.concat(frames)
    all_rows.to_csv(output/"replay.csv", index=False)
    for group in (blocks, extra):
        table = all_rows[all_rows.family.isin(group)].groupby(["family","design"]).mean(numeric_only=True)
        print(group, table.groupby("design").mean().T.to_string())
    print('::orx:: {"phase":"synthetic","step":0,"of":1}')
    sim = synthetic()
    sim.to_csv(output/"synthetic.csv", index=False)
    print(sim.groupby(["strength","loading"])[[c for c in sim if c.endswith("native_ei")]].mean().to_string())
    print('::orx:: {"phase":"synthetic","step":1,"of":1}')


if __name__ == "__main__":
    main()
