"""Where EI and logEI part company, and whether it is a different purchase.

    python scripts/logei_divergence_audit.py
    python scripts/logei_divergence_audit.py --out results/logei_divergence.json

``logei`` is a strictly increasing function of ``ei``, so the two rank
candidates identically wherever EI is representable. Across the generality
sweep they agree on top-k recall in every cell, and on the AUC trace in almost
every cell. The exceptions are the interesting part, and a count of them is not
enough: an AUC gap is consistent with two very different events.

1. The campaign bought a DIFFERENT COMPOUND. That would be a real selection
   change, and if it ran one way systematically it could move the multitask
   gain.
2. The campaign bought THE SAME BATCH in a different within-batch order. The
   AUC integrates the trace one purchase at a time, so reordering ten
   compounds inside one batch moves it slightly even though the same ten
   assays were run. A batch is acquired in parallel; its internal order is an
   artefact of the metric, not a decision.

Only the first would matter, and the two are indistinguishable from the stored
summaries. This re-runs exactly the campaigns that differ, under both rules,
from the configuration recorded in the artefacts themselves, and reports which
of the two happened.

It is cheap because it is targeted. A whole cell is hundreds of campaigns; the
ones that differ are a handful, and only those are recomputed.

WHY A TIE CAN SURVIVE WITHOUT ANY UNDERFLOW. ``select_batch`` breaks ties with
``1e-12 * standard_normal`` so that a flat acquisition surface does not make
every seed buy the same low-index compound. Two distinct molecules can have EI
values that agree to within that jitter without either being anywhere near
zero, and the jitter then settles their order. Under ``logei`` the same pair is
separated on a log scale, where the same jitter is negligible, so the order can
differ. That is a property of the tie-break, not of underflow, and this script
records the gap alongside the jitter scale so the two cannot be confused.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import dense_block_campaign as dbc  # noqa: E402
from dense_block_h1 import build_block, drop_censored, nanomolar_potency  # noqa: E402
from molbo.surrogate import fingerprint_matrix, tanimoto_gram  # noqa: E402

RESULTS = ROOT / "results" / "generality"
SOURCE = "data/cache/tdc/bindingdb_ic50.csv"
BASELINE = "ei"
JITTER = 1e-12
"""The tie-break scale in ``molbo.acquisition.select_batch`` and in the
campaign's own ``argsort``. Named so the gaps below are read against it."""


def pairs(results: Path, rule: str) -> list[tuple[str, int, dict, dict]]:
    """Cells holding both ``rule`` and the baseline, with their artefacts."""
    out = []
    for path in sorted(results.glob(f"gen_{rule}_*.json")):
        m = re.match(rf"gen_{rule}_([a-z0-9]+)_b(\d+)\.json$", path.name)
        if not m:
            continue
        base = path.with_name(f"gen_{BASELINE}_{m.group(1)}_b{m.group(2)}.json")
        if not base.exists():
            continue
        out.append((m.group(1), int(m.group(2)),
                    json.loads(base.read_text(encoding="utf-8")),
                    json.loads(path.read_text(encoding="utf-8"))))
    return out


def differing_campaigns(base: dict, other: dict) -> dict[str, list[int]]:
    """Per arm, the campaign indices whose stored numbers are not identical."""
    out = {}
    for arm in sorted(set(base["arms"]) & set(other["arms"])):
        bad: set[int] = set()
        for metric in ("auc", "recall"):
            x = np.asarray(base["arms"][arm].get(metric, []), dtype=float)
            y = np.asarray(other["arms"][arm].get(metric, []), dtype=float)
            if x.shape == y.shape:
                bad |= set(np.flatnonzero(x != y).tolist())
        if bad:
            out[arm] = sorted(bad)
    return out


def load_block(family: str, source: str, pile_frac: float):
    families = {**dbc.FAMILIES, **dbc.PANEL_FAMILIES}
    mapping = families[family]
    block, _ = build_block(mapping, source=Path(source),
                           potency=nanomolar_potency)
    targets = [t for t in mapping.values() if t in block.columns]
    block, _ = drop_censored(block, targets, pile_frac=pile_frac, verbose=False)
    K = tanimoto_gram(*(2 * (fingerprint_matrix(block.smiles.tolist()),)))
    return K, block[targets].to_numpy(float), targets


def one_campaign(K, vals, targets, cfg, *, ti, r, arm, rule):
    """A single campaign, traced, configured from the artefact's own record."""
    y = vals[:, ti]
    others = [j for j in range(len(targets)) if j != ti]
    g = np.random.default_rng(cfg["seed"] + 1009 * r + 97 * ti)
    hist = dbc.draw_history(K, y, cfg["history"] * len(others), g,
                            cluster_frac=cfg["history_cluster"],
                            exclude_top=cfg["history_excludes_top"],
                            k=cfg["k"], prefer=None, prefer_alpha=0.0)
    aux_idx = [hist[a * cfg["history"]:(a + 1) * cfg["history"]]
               for a in range(len(others))]
    aux_val = [vals[aux_idx[a], others[a]] for a in range(len(others))]
    rounds = []

    def cb(ev):
        if ev["acq"] is None:
            return
        rounds.append({"round": int(ev["round"]),
                       "eligible": np.asarray(ev["eligible"]).copy(),
                       "acq": np.asarray(ev["acq"], dtype=float).copy(),
                       "selected": np.asarray(ev["selected"]).copy()})

    seq, idx = dbc.run_campaign(
        K, y, aux_idx, aux_val, arm=arm, budget=cfg["budget"],
        batch=cfg["batch"], n_init=cfg["n_init"], k=cfg["k"],
        acquisition=rule, rng=np.random.default_rng(
            cfg["seed"] + 1009 * r + 97 * ti), trace=cb)
    return idx, rounds


def audit_campaign(K, vals, targets, cfg, *, ti, r, arm, rule) -> dict:
    """Compare one campaign under the baseline and under ``rule``."""
    idx_a, rounds_a = one_campaign(K, vals, targets, cfg, ti=ti, r=r, arm=arm,
                                   rule=BASELINE)
    idx_b, rounds_b = one_campaign(K, vals, targets, cfg, ti=ti, r=r, arm=arm,
                                   rule=rule)
    same_set = set(idx_a.tolist()) == set(idx_b.tolist())
    same_order = bool(np.array_equal(idx_a, idx_b))
    positions = (np.flatnonzero(idx_a != idx_b).tolist()
                 if idx_a.shape == idx_b.shape else [])

    reordered, replaced, detail = 0, 0, []
    for ra, rb in zip(rounds_a, rounds_b):
        if np.array_equal(ra["selected"], rb["selected"]):
            continue
        batch_same_set = (set(ra["selected"].tolist())
                          == set(rb["selected"].tolist()))
        acq, cand = ra["acq"], ra["eligible"]
        pos = np.searchsorted(cand, ra["selected"])
        inside = np.sort(acq[pos])
        order = np.argsort(-acq)
        take = len(ra["selected"])
        detail.append({
            "round": ra["round"],
            "batch_same_set": bool(batch_same_set),
            # The closest pair inside the batch, against the jitter that
            # ordered them. A gap at or below the jitter means the tie-break
            # chose, and that is the whole mechanism.
            "min_gap_inside_batch": (float(np.min(np.abs(np.diff(inside))))
                                     if len(inside) > 1 else None),
            "gap_at_batch_boundary": (
                float(acq[order[take - 1]] - acq[order[take]])
                if take < len(acq) else None),
            "candidates_exactly_zero": int((acq == 0.0).sum()),
            "n_candidates": int(len(acq)),
        })
        reordered += batch_same_set
        replaced += not batch_same_set
    return {"target_index": ti, "target": targets[ti], "repeat": r, "arm": arm,
            "same_compound_set": bool(same_set), "same_order": same_order,
            "positions_differing": positions,
            "rounds_reordered": reordered, "rounds_replaced": replaced,
            "rounds": detail}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule", default="logei")
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "logei_divergence.json")
    args = p.parse_args(argv)

    found = pairs(args.results, args.rule)
    if not found:
        raise SystemExit(f"no gen_{args.rule}_* cell with a matching "
                         f"gen_{BASELINE}_* cell under {args.results}")

    cells, blocks = [], {}
    for family, budget, base, other in found:
        diffs = differing_campaigns(base, other)
        n_campaigns = len(base["arms"]["mt"]["auc"])
        record = {"family": family, "budget": budget,
                  "n_campaigns": n_campaigns,
                  "arms_compared": sorted(set(base["arms"]) & set(other["arms"])),
                  "n_differing": sum(len(v) for v in diffs.values()),
                  "campaigns": []}
        if diffs:
            if family not in blocks:
                blocks[family] = load_block(family, args.source,
                                            base.get("pile_frac", 0.02))
            K, vals, targets = blocks[family]
            cfg = {k: base[k] for k in ("seed", "history", "history_cluster",
                                        "history_excludes_top", "k", "budget",
                                        "batch", "n_init")}
            for arm, indices in diffs.items():
                for i in indices:
                    ti, r = divmod(i, base["repeats"])
                    record["campaigns"].append(audit_campaign(
                        K, vals, targets, cfg, ti=ti, r=r, arm=arm,
                        rule=args.rule))
        cells.append(record)
        print(f"  {family} b{budget}: {record['n_differing']} of "
              f"{n_campaigns * len(record['arms_compared'])} campaigns differ")

    every = [c for cell in cells for c in cell["campaigns"]]
    gaps = [r["min_gap_inside_batch"] for c in every for r in c["rounds"]
            if r["min_gap_inside_batch"] is not None]
    summary = {
        "rule": args.rule, "baseline": BASELINE,
        "cells_compared": len(cells),
        "cells_with_a_difference": sum(c["n_differing"] > 0 for c in cells),
        "campaigns_compared": sum(c["n_campaigns"] * len(c["arms_compared"])
                                  for c in cells),
        "campaigns_differing": len(every),
        "campaigns_buying_a_different_set": sum(
            not c["same_compound_set"] for c in every),
        "rounds_reordered": sum(c["rounds_reordered"] for c in every),
        "rounds_replaced": sum(c["rounds_replaced"] for c in every),
        "min_gap_inside_batch": min(gaps) if gaps else None,
        "max_gap_inside_batch": max(gaps) if gaps else None,
        "jitter_scale": JITTER,
        "rounds_with_any_exact_zero": sum(
            r["candidates_exactly_zero"] > 0 for c in every for r in c["rounds"]),
    }
    print(f"\n  {summary['campaigns_differing']} of "
          f"{summary['campaigns_compared']} campaigns differ at all")
    print(f"  of those, {summary['campaigns_buying_a_different_set']} bought a "
          "different set of compounds")
    print(f"  rounds where the same batch was reordered: "
          f"{summary['rounds_reordered']}; where a member was replaced: "
          f"{summary['rounds_replaced']}")
    if gaps:
        print(f"  closest pair inside a reordered batch: "
              f"{min(gaps):.3e}, against a tie-break of {JITTER:g}")
    print(f"  rounds in which any candidate had EI exactly 0.0: "
          f"{summary['rounds_with_any_exact_zero']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "cells": cells},
                                   indent=1, default=float), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
