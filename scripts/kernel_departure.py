"""How far each representation actually moves the kernel.

    python scripts/kernel_departure.py

A sweep over "alternative molecular kernels" is only a test of generality if
the alternatives are alternatives. Two of the three representations first
proposed for this sweep turned out to correlate above 0.97 with the study's
own, which would have let a gain survive something close to a copy of itself
and be reported as robust. This measures the departure so that the claim rests
on a number rather than on the names of the fingerprints.

The numbers are measured on the sweep's own blocks, not on a convenient
subset. Each family's block is obtained by running the campaign's own loading
and filtering path and stopping at the moment the Gram matrix would be built,
so the molecules compared here are exactly the molecules the campaign scores.
Replaying production code rather than reimplementing it is the same choice
the signed-fit audit makes, and for the same reason: a reimplementation can
agree with the original everywhere except where it matters.

Writes results/kernel_departure.json.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from molbo import representations  # noqa: E402

CELLS = ROOT / "results" / "generality"
OUT = ROOT / "results" / "kernel_departure.json"

#: The cheapest cell of each family, since the block depends on the family and
#: the filters rather than on the budget. Read from the artefacts on disk so a
#: family added to the sweep appears here without an edit.
BASELINE = representations.DEFAULT

class _BlockReached(Exception):
    """Raised once the molecule list is in hand, to stop before the campaign."""

def load_campaign():
    spec = importlib.util.spec_from_file_location(
        "dense_block_campaign", ROOT / "scripts" / "dense_block_campaign.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def cells_by_family() -> dict:
    """One cell per family, the cheapest, with the settings it was run at."""
    out = {}
    for path in sorted(CELLS.glob("gen_ei_*.json")):
        art = json.loads(path.read_text())
        family, budget = art["family"], int(art["budget"])
        if family not in out or budget < out[family]["budget"]:
            out[family] = {"budget": budget, "history": int(art["history"]),
                           "pile_frac": art.get("pile_frac"),
                           "n_pool": int(art["n_pool"])}
    return out

def smiles_for(campaign, family: str, settings: dict) -> list[str]:
    """The molecules the campaign would build its kernel from.

    Obtained by letting the campaign do its own loading and filtering and
    intercepting the one call that turns molecules into a matrix.
    """
    captured: dict = {}
    real = representations.gram

    def intercept(smiles_list, representation=BASELINE):
        captured["smiles"] = list(smiles_list)
        raise _BlockReached

    argv = ["--family", family,
            "--budget", str(settings["budget"]),
            "--history", str(settings["history"]),
            "--acquisition", "ei", "--arms", "stl",
            "--repeats", "1", "--out", "/dev/null"]
    if settings.get("pile_frac") is not None:
        argv += ["--pile-frac", str(settings["pile_frac"])]

    representations.gram = intercept
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            campaign.main(argv)
    except _BlockReached:
        pass
    finally:
        representations.gram = real
    if "smiles" not in captured:
        raise SystemExit(f"{family}: the campaign never reached its kernel")
    return captured["smiles"]

def off_diagonal(K: np.ndarray) -> np.ndarray:
    iu = np.triu_indices_from(K, k=1)
    return K[iu]

def departure(smiles: list[str]) -> dict:
    """Agreement with the baseline kernel, entry by entry.

    The diagonal is excluded. Every representation here scores a molecule as
    identical to itself, so including it would add a block of exact agreement
    that belongs to no representation in particular and would pull every
    correlation towards one by an amount set by the pool size.
    """
    base = off_diagonal(representations.gram(smiles, BASELINE))
    out = {}
    for name in sorted(representations.REPRESENTATIONS):
        if name == BASELINE:
            continue
        other = off_diagonal(representations.gram(smiles, name))
        out[name] = {
            "pearson": float(np.corrcoef(base, other)[0, 1]),
            "spearman": float(spearmanr(base, other).statistic),
            "mean_abs_gap": float(np.abs(base - other).mean()),
            "axis": representations.REPRESENTATIONS[name]["axis"],
        }
    return out

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", nargs="+", metavar="NAME",
                        help="measure only these families. The pooled summary "
                             "is then over those families alone, so a partial "
                             "run is for checking the machinery rather than "
                             "for quoting.")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    campaign = load_campaign()
    plan = cells_by_family()
    if args.families:
        missing = set(args.families) - set(plan)
        if missing:
            raise SystemExit(f"no cells for {', '.join(sorted(missing))}")
        plan = {f: plan[f] for f in args.families}
    if not plan:
        raise SystemExit(f"no cells under {CELLS}")

    per_family, pooled = {}, {}
    for family, settings in sorted(plan.items(), key=lambda kv: kv[1]["n_pool"]):
        smiles = smiles_for(campaign, family, settings)
        if len(smiles) != settings["n_pool"]:
            raise SystemExit(
                f"{family}: replay sees {len(smiles)} compounds but the stored "
                f"cell recorded {settings['n_pool']}, so the block moved")
        per_family[family] = departure(smiles)
        print(f"  {family:10} n={len(smiles):5d}  " + "  ".join(
            f"{k} {v['pearson']:.3f}" for k, v in sorted(per_family[family].items())))

    for name in sorted({k for f in per_family.values() for k in f}):
        values = [f[name]["pearson"] for f in per_family.values()]
        pooled[name] = {"min": float(min(values)), "max": float(max(values)),
                        "mean": float(np.mean(values))}

    out_path = Path(args.out)
    out_path.write_text(json.dumps(
        {"baseline": BASELINE, "per_family": per_family, "pooled": pooled},
        indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {out_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
