"""Per-family block characteristics for the manuscript's dataset table.

    python scripts/family_table.py --tex report/generated/table_families.tex

A reviewer reading a transfer paper asks first how related the targets
actually are, and the six-family comparison never says. This reads each
family's block straight from the provenance recorded in its campaign
artefact, re-applies the project's own censoring filter, and reports the
pool size and the pairwise target correlations the campaigns actually saw.

Nothing here is re-derived by hand: the block CSV, the censoring parameter
and the target list all come from the stored run, so the table cannot drift
from the experiments it describes.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dense_block_campaign import FAMILIES  # noqa: E402
from dense_block_h1 import build_block, drop_censored  # noqa: E402

# Uniform history is the manuscript's main design, so read the uniform runs.
PATTERN = "results/winleak_*.json"
# The verified crossed control, which is both where the family list comes from
# and where the fitted multi-task gains are read.
CROSSED = ROOT / "results" / "crossed_auxiliary_v1" / "full"


def families() -> dict[str, dict]:
    """family -> block provenance, rebuilt rather than read out of a run.

    This used to take ``block_csv``, ``targets`` and ``n_pool`` out of the
    ``winleak_*`` campaign artefacts, which are the run class
    report/supplement.tex disavows.  The block is a property of the data and
    of ``FAMILIES``, not of any campaign, so it is rebuilt here through the
    same two calls the verified summarizer uses --
    ``build_block`` then ``drop_censored(pile_frac=0.02)``.  The rebuilt pool
    size is checked against the stored one wherever a legacy artefact exists,
    which keeps the agreement of the two paths as a control while removing the
    dependency on one of them.

    Which families to report is read off the crossed control's checkpoints,
    so the table covers the families the manuscript actually ran rather than
    every entry in ``FAMILIES`` -- that dict also names panels no campaign
    was ever run on, and including them would put empty rows in the table and
    change the n of the coupling association.
    """
    if not CROSSED.is_dir():
        raise SystemExit(f"{CROSSED} is missing; run "
                         "experiments/02_crossed_c1_c2.sh first")
    out: dict[str, dict] = {}
    for d in sorted(p for p in CROSSED.iterdir() if p.is_dir()):
        fam = d.name
        if not any(d.glob("*.json")):
            continue
        if fam not in FAMILIES:
            raise SystemExit(f"{fam} has crossed runs but is not in FAMILIES")
        block, path = build_block(FAMILIES[fam])
        targets = [t for t in FAMILIES[fam].values() if t in block.columns]
        kept, _piles = drop_censored(block, targets, pile_frac=0.02,
                                     verbose=False)
        stored = stored_pool(fam)
        if stored is not None and stored != len(kept):
            raise SystemExit(
                f"{fam}: rebuilt pool {len(kept)} but the stored campaign "
                f"records {stored}; the block has moved under the results")
        out[fam] = {"block_csv": str(path), "targets": targets,
                    "n_block": len(block), "n_pool": len(kept),
                    "stored_pool": stored}
    return out


def stored_pool(fam: str) -> int | None:
    """The pool size a stored campaign recorded, for the agreement check."""
    sizes = set()
    for f in sorted(glob.glob(str(ROOT / "results" / f"winleak_{fam}_b*.json"))):
        sizes.add(int(json.loads(Path(f).read_text(encoding="utf-8"))["n_pool"]))
    if not sizes:
        return None
    if len(sizes) > 1:
        raise SystemExit(f"{fam}: stored campaigns disagree on n_pool {sizes}")
    return sizes.pop()


def row(fam: str, prov: dict) -> dict:
    block, _path = build_block(FAMILIES[fam])
    targets = list(prov["targets"])
    missing = int(block[targets].isna().to_numpy().sum())
    kept, _piles = drop_censored(block, targets, pile_frac=0.02, verbose=False)
    rhos = [float(spearmanr(kept[a], kept[b]).statistic)
            for a, b in itertools.combinations(targets, 2)]
    return {
        "family": fam.upper(), "targets": targets,
        "n_block": len(block), "n_pool": len(kept),
        "stored_pool": prov["stored_pool"],
        "missing_entries": missing,
        "rho_median": float(np.median(rhos)),
        "rho_min": float(np.min(rhos)), "rho_max": float(np.max(rhos)),
    }


def coupling_vs_gain(rows: list[dict]) -> dict:
    """Does a family's measured coupling predict how its arms did?

    Post-hoc and over six families, so this is descriptive. It is reported
    because it is the mechanism the pooling result implies: a fully pooled GP
    assumes one shared function, so it should pay where a family nearly is one
    and cost where it is not. The per-cell gains are the published ones.
    """
    gains: dict[str, dict[str, list[float]]] = {}
    # The fitted multi-task arm comes from the crossed control, whose MM and
    # stl recall vectors the summarizer checks campaign by campaign against
    # the stored legacy ones; the two are the same series, so this is a change
    # of provenance and not of value.  The pooled arm has no counterpart
    # there -- the crossed control runs stl, MM, MP, PM and PP only -- so it
    # is still read from the campaign artefacts.  Those are measured runs
    # with no permutation in them, which is what the supplement's disavowal
    # is about, so the pooled association does not inherit that problem.
    for d in sorted(p for p in CROSSED.iterdir() if p.is_dir()):
        per_budget: dict[int, list[float]] = {}
        for f in sorted(d.glob("*.json")):
            case = json.loads(f.read_text(encoding="utf-8"))
            for budget in case["budgets"]:
                delta = (case["sequential"]["MM"]["recall"][str(budget)]
                         - case["sequential"]["stl"]["recall"][str(budget)])
                per_budget.setdefault(int(budget), []).append(delta * 100.0)
        if per_budget:
            gains.setdefault(d.name.upper(), {})["mt"] = [
                float(np.mean(v)) for _b, v in sorted(per_budget.items())]
    for f in sorted(glob.glob(str(ROOT / PATTERN))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        arms = d.get("arms") or {}
        if "pooled" not in arms:
            continue
        base = np.asarray(arms["stl"]["recall"], float)
        v = (np.asarray(arms["pooled"]["recall"], float) - base) * 100.0
        gains.setdefault(d["family"].upper(), {}).setdefault(
            "pooled", []).append(float(v.mean()))

    fams = [r["family"] for r in rows]
    rho = [r["rho_median"] for r in rows]
    out = {"families": fams, "rho_median": rho}
    for arm in ("mt", "pooled"):
        y = [float(np.mean(gains[f][arm])) for f in fams]
        s = spearmanr(rho, y)
        out[arm] = {"gain": y, "rho": float(s.statistic), "p": float(s.pvalue)}
    return out


def macros(assoc: dict) -> str:
    L = ["% Generated by scripts/family_table.py -- do not edit."]
    for arm, base in (("pooled", "PooledCoupling"), ("mt", "MtCoupling")):
        L.append(f"\\newcommand{{\\rho{base}}}{{${assoc[arm]['rho']:+.3f}$}}")
        L.append(f"\\newcommand{{\\p{base}}}{{${assoc[arm]['p']:.3f}$}}")
    L.append(f"\\newcommand{{\\nCouplingFamilies}}{{{len(assoc['families'])}}}")
    return "\n".join(L) + "\n"


def tex(rows: list[dict]) -> str:
    out = [r"\begin{tabular}{llrrc}", r"\toprule",
           r"Family & Targets & Block & Pool & Pairwise $\rho$ "
           r"(median [min, max]) \\", r"\midrule"]
    for r in rows:
        out.append(
            "%s & \\texttt{%s} & %s & %s & %.2f [%.2f, %.2f] \\\\"
            % (r["family"], ", ".join(r["targets"]).replace("_", r"\_"),
               f'{r["n_block"]:,}', f'{r["n_pool"]:,}',
               r["rho_median"], r["rho_min"], r["rho_max"]))
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", type=Path)
    a = ap.parse_args()

    rows = [row(f, p) for f, p in sorted(families().items())]
    hdr = f'{"family":8s}{"block":>8s}{"pool":>8s}{"stored":>8s}{"miss":>6s}  rho median [min, max]'
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        flag = "" if r["n_pool"] == r["stored_pool"] else "   <-- POOL MISMATCH"
        print("%-8s%8s%8s%8s%6d  %+.3f [%+.3f, %+.3f]%s"
              % (r["family"], f'{r["n_block"]:,}', f'{r["n_pool"]:,}',
                 f'{r["stored_pool"]:,}', r["missing_entries"],
                 r["rho_median"], r["rho_min"], r["rho_max"], flag))
    assoc = coupling_vs_gain(rows)
    print("\ncoupling vs family gain (post-hoc, n=%d):" % len(assoc["families"]))
    for arm in ("pooled", "mt"):
        print("   %-6s Spearman %+.3f  p=%.3f" % (arm, assoc[arm]["rho"], assoc[arm]["p"]))

    if a.tex:
        a.tex.parent.mkdir(parents=True, exist_ok=True)
        a.tex.write_text(tex(rows), encoding="utf-8")
        mac = a.tex.with_name("macros_families.tex")
        mac.write_text(macros(assoc), encoding="utf-8")
        print(f"\nwrote {a.tex} and {mac}")


if __name__ == "__main__":
    main()
