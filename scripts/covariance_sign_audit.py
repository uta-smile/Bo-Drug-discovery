"""Did the `mt_free` fits ever *select* a negative task correlation?

    python scripts/covariance_sign_audit.py --out results/covariance_sign_audit.json

``SIGNED_RHO_GRID`` offers negative candidates to the coordinate ascent, but
offering is not choosing. If no fit ever selected a negative off-diagonal then
the campaign tested *pair-specific* coupling and not *signed* coupling, and a
sentence claiming the sign restriction was lifted would be false. The
distinction is not cosmetic: it is the difference between answering half of
Reviewer 2's question and claiming to have answered all of it.

The campaign itself cannot answer this. ``run_campaign`` fits the model and
consumes its posterior in the next statement, then drops it on the following
round; ``parameter_snapshot`` is never called and no fitted ``B`` reaches the
stored JSON. Rather than reimplement the fit here -- which would measure this
script's idea of the campaign instead of the campaign -- this runs the real
``dense_block_campaign.main`` with ``CoregionalisedGP`` wrapped so that every
fit records the matrix it selected. The arm, the data, the history draw, the
grid and the rng stream are therefore the campaign's own, byte for byte.

By default every family is replayed at its own recorded ``repeats``, so a plain
run reproduces the committed artefact and the staged regeneration cannot
quietly lower the fidelity behind a published fraction. That costs tens of
minutes, which is why ``--repeats`` exists: the question is a selection
frequency rather than an effect size, so a handful of repeats measures it well
enough to iterate on. A smaller number is the right choice while working and
the wrong one to leave in an artefact the manuscript quotes, so it has to be
asked for rather than inherited. The number of fits behind every reported
fraction is written to the output and should be quoted with it.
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import dense_block_campaign as dbc
from molbo.surrogate import CoregionalisedGP

# Off-diagonals below this count as negative. The fit can only return grid
# values, and the smallest negative one is -0.3, so any tolerance well inside
# that separates "chose a negative" from "chose zero" without a judgement call.
NEG_TOL = -1e-9


def audit_family(family: str, cell: dict, repeats: int, tmp_out: Path) -> dict:
    """Run one `mt_free` campaign cell, recording every task covariance fitted.

    Every setting but ``repeats`` is taken from ``cell``, the stored campaign
    artefact. Passing them explicitly rather than letting argparse defaults
    apply is the whole point: the campaign's own default batch is 5 and these
    cells ran at 10, and a replay at the wrong batch fits the model at
    different states from the run it claims to audit.

    Returns the per-family tally. The campaign writes its own JSON to
    ``tmp_out``; this function reads nothing back from it, because the
    quantity of interest never reaches that file.
    """
    budget, history = cell["budget"], cell["history"]
    fits: list[np.ndarray] = []

    class RecordingGP(CoregionalisedGP):
        """`CoregionalisedGP`, plus a copy of the matrix each fit selected."""

        def fit_gram(self, K, idx_per_task, y_per_task):
            out = super().fit_gram(K, idx_per_task, y_per_task)
            fits.append(np.array(self._B, dtype=float, copy=True))
            return out

    original = dbc.CoregionalisedGP
    dbc.CoregionalisedGP = RecordingGP
    try:
        dbc.main([
            "--family", family,
            "--budget", str(budget),
            "--history", str(history),
            "--batch", str(cell["batch"]),
            "--n-init", str(cell["n_init"]),
            "--k", str(cell["k"]),
            "--repeats", str(repeats),
            "--seed", str(cell["seed"]),
            "--acquisition", cell["acquisition"],
            "--pile-frac", str(cell["pile_frac"]),
            "--arms", "mt_free",
            "--out", str(tmp_out),
        ])
    finally:
        dbc.CoregionalisedGP = original

    if not fits:
        raise RuntimeError(f"{family}: no task covariance was recorded; the "
                           "campaign did not reach the coregionalised arm")

    n_tasks = fits[0].shape[0]
    upper = np.triu_indices(n_tasks, 1)
    off = np.array([B[upper] for B in fits])          # (n_fits, n_pairs)
    neg_cells = off < NEG_TOL
    with_negative = neg_cells.any(axis=1)
    return {
        "family": family,
        "budget": budget,
        "history": history,
        "batch": cell["batch"],
        "repeats": repeats,
        "campaign_repeats": cell["repeats"],
        "n_tasks": int(n_tasks),
        "n_fits": int(len(fits)),
        "n_pairs_per_fit": int(off.shape[1]),
        "fits_with_negative_entry": int(with_negative.sum()),
        "fraction_fits_with_negative_entry": float(with_negative.mean()),
        "negative_pair_entries": int(neg_cells.sum()),
        "total_pair_entries": int(neg_cells.size),
        "fraction_pair_entries_negative": float(neg_cells.mean()),
        "min_off_diagonal": float(off.min()),
        "max_off_diagonal": float(off.max()),
        "mean_off_diagonal": float(off.mean()),
        # What the ascent actually picked, so a reader can see whether the
        # negative candidates were merely unselected or never competitive.
        "selected_values": sorted(float(v) for v in np.unique(off)),
    }


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families", nargs="+", default=None,
                   help="default: every family with a stored generality cell")
    p.add_argument("--results", type=Path,
                   default=ROOT / "results" / "generality",
                   help="stored campaign cells, read for their exact settings")
    p.add_argument("--acquisition", default="ei")
    p.add_argument("--repeats", type=int, default=None,
                   help="repeats per family. The default is each cell's own "
                        "recorded value, so a plain run reproduces the "
                        "committed artefact. A smaller number measures the "
                        "same selection frequency far faster and is the right "
                        "choice while iterating, but it is not the number the "
                        "manuscript quotes, so it has to be asked for")
    p.add_argument("--out", type=Path,
                   default=ROOT / "results" / "covariance_sign_audit.json")
    p.add_argument("--scratch", type=Path, default=None,
                   help="where the replayed campaign writes its own JSON")
    args = p.parse_args(argv)

    # Settings come from the stored cells rather than from defaults here, so
    # the audit cannot drift away from the run it is auditing.
    cells: dict[str, dict] = {}
    for path in sorted(args.results.glob(f"gen_{args.acquisition}_*.json")):
        cell = json.loads(path.read_text(encoding="utf8"))
        family = cell["family"]
        # The smallest budget per family: fewest rounds to replay, and every
        # round fits the model once per target either way.
        if family not in cells or cell["budget"] < cells[family]["budget"]:
            cells[family] = cell
    if not cells:
        raise SystemExit(f"no stored cells under {args.results}")

    families = args.families or sorted(cells)
    missing = [f for f in families if f not in cells]
    if missing:
        raise SystemExit(f"no stored cell for: {', '.join(missing)}")

    scratch = args.scratch or (args.out.parent / "_sign_audit_replay")
    scratch.mkdir(parents=True, exist_ok=True)

    per_family = []
    for family in families:
        cell = cells[family]
        # None means the cell's own fidelity. Resolved per family rather than
        # once, because a cell is free to have run at a different number and
        # the audit should follow whatever it is auditing.
        repeats = args.repeats if args.repeats is not None else int(cell["repeats"])
        print(f"[sign-audit] {family} budget={cell['budget']} "
              f"history={cell['history']} repeats={repeats}", flush=True)
        per_family.append(audit_family(
            family, cell, repeats,
            scratch / f"replay_{family}.json"))

    # What was actually replayed, not what was asked for. Recording the
    # request would write `null` whenever the default resolves per cell, and
    # the fidelity behind a reported fraction is the thing a reader needs.
    used = sorted({int(f["repeats"]) for f in per_family})

    n_fits = sum(f["n_fits"] for f in per_family)
    n_neg = sum(f["fits_with_negative_entry"] for f in per_family)
    n_cells = sum(f["total_pair_entries"] for f in per_family)
    n_neg_cells = sum(f["negative_pair_entries"] for f in per_family)
    result = {
        "question": "did any mt_free fit select a negative off-diagonal",
        "grid": list(dbc.SIGNED_RHO_GRID),
        "negative_candidates_offered": [v for v in dbc.SIGNED_RHO_GRID if v < 0],
        "acquisition": args.acquisition,
        "repeats_per_family": used[0] if len(used) == 1 else used,
        "n_families": len(per_family),
        "n_fits": n_fits,
        "fits_with_negative_entry": n_neg,
        "fraction_fits_with_negative_entry": (n_neg / n_fits) if n_fits else None,
        "total_pair_entries": n_cells,
        "negative_pair_entries": n_neg_cells,
        "fraction_pair_entries_negative": (n_neg_cells / n_cells) if n_cells else None,
        "min_off_diagonal": min(f["min_off_diagonal"] for f in per_family),
        "per_family": per_family,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False),
                        encoding="utf8")
    print(f"\n{args.out}")
    print(f"  fits audited            {n_fits}")
    print(f"  with a negative entry   {n_neg} "
          f"({100 * n_neg / n_fits:.1f}%)" if n_fits else "")
    print(f"  most negative selected  {result['min_off_diagonal']:+.3f}")
    for f in per_family:
        print(f"    {f['family']:<10s} {f['fits_with_negative_entry']:>4d}/"
              f"{f['n_fits']:<5d} min {f['min_off_diagonal']:+.3f}")
    return result


if __name__ == "__main__":
    main()
