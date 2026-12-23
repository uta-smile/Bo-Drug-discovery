"""C1 on a second dataset: does the central control reproduce outside BindingDB?

    python scripts/run_kiba_c1.py --dry-run
    python scripts/run_kiba_c1.py --only k02 k07 k10     # the spanning three
    python scripts/run_kiba_c1.py                         # the whole panel

THE GAP. The main text rests entirely on BindingDB. `report/paper.tex` names no
second dataset, and the complementary KIBA, ChEMBL and DOCKSTRING work in the
supplement examines assay allocation, historical-data reuse and initial compound
selection, which are different questions. A referee asking whether the control
reproduces elsewhere currently has no answer.

WHAT C1 IS, AND WHY THIS SCRIPT DOES NOT USE THE CROSSED RUNNER. The manuscript
reports C1 as the contrast ``MM - PP`` (see ``CONTRASTS`` in
``scripts/revision_controls_tables.py``). Reading how the four arms are built in
``crossed_auxiliary.run_case``: ``MM`` and ``PP`` are plain
``CoregionalisedGP().fit_gram`` calls on measured and on permuted responses, and
only ``MP`` and ``PM`` need ``donor.recondition``. So C1 is the campaign's ``mt``
arm run twice, once each way, and only C2 needs the crossed machinery -- which is
hard-wired to BindingDB in five places and whose summarizer discovers families
from directories on disk, so a KIBA directory in the published archive would
silently move ``\\crossPrimary``. C1 needs none of that.

THE PERMUTATION HAS TO BE THE RIGHT ONE. The crossed protocol permutes "only the
actually observed responses within each auxiliary target", which is
``--aux-permutation-scope history``. The flag's default is ``library``, the
legacy whole-column permutation, and that is a different null. Running the
default here would reproduce something the manuscript does not report.

THE PANEL IS DERIVED, NOT TYPED. Nothing below names a block or a count. The
candidate set is whichever cached KIBA blocks clear the pool floor and fall
inside the coupling range the BindingDB families themselves span, both measured
here rather than quoted. Blocks are then taken in descending coupling, rejecting
any that shares more than ``OVERLAP_MAX`` targets with one already taken.

Selection is on the coupling axis deliberately. C1 asks whether a gain survives
permutation, so it has to be tested where a gain exists; the highest-coupled
mutually-disjoint panel gives the control the best chance of being informative
rather than the best chance of agreeing with us.

WHAT THIS PANEL IS NOT. The seven blocks are **not** seven independent
replications. KIBA is one profiling campaign over one compound set, so the blocks
share most of their compounds (median pairwise Jaccard about 0.80, and across all
33 large cached blocks not one pair of 528 falls below 0.20), where the seven
BindingDB families are near-disjoint libraries (median pairwise Jaccard 0.0000,
16 of 21 pairs sharing no compound at all). The inference unit here is the
dataset, n = 1. A signed-rank test over these blocks would report unanimity
across seven views of one library while looking exactly like the family-level
test the manuscript already runs, in a paper whose p-values all sit on their
exact-test floor. The summariser must not compute one.

COUPLING IS MEASURED ON THE RAW BLOCK, which is the matrix the campaign actually
sees. ``find_dense_blocks --labelled`` measures it after the censoring filter,
and on KIBA that filter leaves 25-99 of about 900 rows, so its stored
``median_rho`` describes a few dozen compounds while the gain is measured over
nine hundred.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dense_block_campaign import FAMILIES, PANEL_FAMILIES, PANELS  # noqa: E402
from dense_block_h1 import CACHE_DIR, drop_censored  # noqa: E402
from find_dense_blocks import blocks_as_families  # noqa: E402

SCAN = ROOT / "results" / "dense_blocks_kiba.json"
SOURCE = PANELS["kiba"]["source"]
POTENCY = PANELS["kiba"]["potency"]
OUT_DIR = ROOT / "results" / "kiba_c1"

MIN_POOL = 800
"""Pool floor. The cached KIBA blocks fall into two families by construction --
the dense scan at 825-904 compounds and the cross-family scan at 428-433 -- and
mixing them would put a 2x pool difference inside the panel, which is the
nuisance variable `cross_family_scan` goes to some trouble to hold still."""

OVERLAP_MAX = 1
"""Stricter than `cross_family_scan`'s own `--max-overlap 2`. Target sharing is
the one dependence between blocks that can be reduced; compound sharing cannot
be, on this dataset, at any threshold."""

BUDGET_FRACTION = 0.22
"""Not a new choice. Every family in the crossed experiment carries budgets at
0.22 and 0.33 of its pool (jak 200/300 on 904, cyp 74/111 on 335), so this is
the protocol's own smaller budget and the effect reported is the smaller-budget
one. The three stored KIBA campaigns used the same fraction."""

HISTORY = 50
"""Free historical observations per auxiliary target, as the six non-cathepsin
BindingDB families use. Coverage is 3*HISTORY/n_pool, about 0.176 here, inside
the 0.166-0.605 range those families span, so the quantity C4 and C5 reason
about is comparable without changing the value."""

REPEATS = 32
"""The count the manuscript uses. Eight is the count section 34 showed is
unreliable: `frac_better` flipped in 5 of 12 cells going 8 -> 32, which is why
the three stored KIBA campaigns are not a baseline this can lean on."""

CAMPAIGN = ["--batch", "10", "--n-init", "10", "--k", "10",
            "--acquisition", "ei", "--seed", "0", "--audit",
            "--arms", "stl", "mt"]

CONDITIONS = {
    # MM: measured auxiliary responses, fitted and conditioned on.
    "measured": [],
    # PP: the same, on responses permuted within each auxiliary target's
    # observed rows. `history`, not the `library` default -- see the header.
    "permuted": ["--aux-shuffle", "--aux-permutation-scope", "history"],
}


def repo_relative(path) -> str:
    """A repository-relative POSIX path, or a loud failure.

    ``block_provenance`` records ``--blocks-from`` exactly as it is given, so an
    absolute path handed to the driver lands in the artefact and a result cut on
    Windows stops matching one cut on Linux. The same argument the provenance
    code already makes about ``as_posix`` over ``str`` applies to the whole
    path, not only its separators.

    This is the single definition used both when the argv is built and when an
    already-written cell is backfilled, so the two cannot drift into agreeing
    only by coincidence. It refuses rather than half-normalising: a path outside
    the repository has no relative form, and writing the absolute one back under
    a function named for normalisation would be worse than not running it.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise SystemExit(
            f"{resolved} is not under {ROOT}; refusing to write a "
            "half-normalised provenance path") from exc


def _median_off_diagonal(frame, targets):
    rho = [spearmanr(frame[a], frame[b]).statistic
           for a, b in itertools.combinations(targets, 2)]
    rho = [r for r in rho if np.isfinite(r)]
    return float(np.nanmedian(rho)) if rho else float("nan")


def c1_families():
    """The families the manuscript's C1 was actually run on.

    Taken from the crossed archive's own directories, not from ``FAMILIES``.
    The registry holds ten; the crossed experiment ran seven, and `abc`, `sstr`
    and `fgfr` are not among them. Reading the registry instead would widen the
    comparison range to cover families C1 never saw -- a number that is correct
    for a scope wider than the sentence using it, which is the failure this
    package keeps finding. `summarize_crossed_auxiliary` takes the same view:
    which families were run is a property of the artefacts on disk.
    """
    stage = ROOT / "results" / "crossed_auxiliary_v1" / "full"
    if not stage.is_dir():
        raise SystemExit(f"{stage} not found; it defines the C1 family set")
    return sorted(d.name for d in stage.iterdir()
                  if d.is_dir() and d.name in FAMILIES)


def bindingdb_coupling_range(families):
    """The coupling span of those families.

    Measured on the clean block, because that is the matrix those campaigns saw;
    the KIBA side is measured on the raw block for the same reason. Comparing a
    filtered correlation with an unfiltered one would be the mistake this
    project already made once on KIBA.
    """
    seen = []
    for name in families:
        key = "-".join(sorted(FAMILIES[name].values())).lower()
        path = CACHE_DIR / f"block_{key}.csv"
        if not path.exists():
            raise SystemExit(f"{name} has no cached block at {path}")
        frame = pd.read_csv(path)
        targets = [c for c in frame.columns if c != "smiles"]
        clean, _ = drop_censored(frame, targets, verbose=False)
        rho = _median_off_diagonal(clean, targets)
        if not np.isfinite(rho):
            raise SystemExit(f"{name} yields no finite coupling")
        seen.append(rho)
    return min(seen), max(seen)


def candidates():
    """Cached KIBA blocks over the pool floor, with coupling and labels."""
    out = []
    for label, mapping in blocks_as_families(SCAN, top=10_000).items():
        key = "-".join(sorted(mapping.values())).lower()
        path = CACHE_DIR / f"block_{SOURCE.stem}_{key}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        targets = [c for c in frame.columns if c != "smiles"]
        if len(frame) < MIN_POOL:
            continue
        out.append({"label": label, "key": key, "n": len(frame),
                    "rho": _median_off_diagonal(frame, targets),
                    "uniprot": sorted(mapping), "targets": set(targets),
                    "block_csv": path.as_posix()})
    return out


def check_labels_have_not_drifted(cands):
    """A scan label is a position, not a name.

    Re-running `find_dense_blocks` at a different `--min-per-target` makes `k10`
    a different set of proteins, and nothing in a stored result would show that
    it had moved. Three of these blocks are also pinned by accession in
    `PANEL_FAMILIES`; where a label and a pin describe the same gene set they
    must agree, which turns the registry into a tripwire for the scan.
    """
    pins = {frozenset(m): name for name, m in PANEL_FAMILIES.items()}
    checked = 0
    for c in cands:
        pinned = pins.get(frozenset(c["uniprot"]))
        if pinned is None:
            continue
        key = "-".join(sorted(PANEL_FAMILIES[pinned].values())).lower()
        if key != c["key"]:
            raise SystemExit(
                f"{c['label']} resolves to {c['key']} but {pinned} pins {key}; "
                "the scan labels have moved and the panel cannot be trusted")
        checked += 1
    return checked


def select_panel(cands, lo, hi):
    """Descending coupling, rejecting a block that overlaps one already taken."""
    inside = sorted((c for c in cands if lo <= c["rho"] <= hi),
                    key=lambda c: -c["rho"])
    panel = []
    for c in inside:
        if all(len(c["targets"] & p["targets"]) <= OVERLAP_MAX for p in panel):
            panel.append(c)
    return panel


def budget_for(n):
    return int(round(BUDGET_FRACTION * n))


def plan(panel, only=None):
    cells = []
    for block in panel:
        if only and block["label"] not in only:
            continue
        for condition, extra in CONDITIONS.items():
            out = OUT_DIR / f"{block['label']}_{condition}.json"
            argv = [PY, str(ROOT / "scripts" / "dense_block_campaign.py"),
                    # Repo-relative: the driver records this string verbatim,
                    # and the subprocess runs with cwd=ROOT so it resolves.
                    "--blocks-from", repo_relative(SCAN),
                    "--family", block["label"],
                    # --blocks-from skips the family-name source fill, so the
                    # dump is named here. --potency is resolved from it, and is
                    # passed anyway so the call reads correctly on its own.
                    "--source", str(SOURCE), "--potency", POTENCY,
                    # The filter leaves 25-99 of ~900 rows on KIBA. Every KIBA
                    # campaign in this repository keeps censored values; it is a
                    # forced protocol difference from the BindingDB arm, not a
                    # choice, and the write-up has to say so.
                    "--keep-censored",
                    "--budget", str(budget_for(block["n"])),
                    "--history", str(HISTORY), "--repeats", str(REPEATS),
                    *CAMPAIGN, *extra, "--out", str(out)]
            cells.append((argv, out, f"{block['label']}/{condition}"))
    return cells


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", metavar="LABEL",
                   help="run only these block labels")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    c1 = c1_families()
    lo, hi = bindingdb_coupling_range(c1)
    cands = candidates()
    pinned = check_labels_have_not_drifted(cands)
    panel = select_panel(cands, lo, hi)
    if not panel:
        raise SystemExit("no cached KIBA block clears the floor and the range")

    print(f"BindingDB coupling range [{lo:+.3f}, {hi:+.3f}] over the "
          f"{len(c1)} families C1 was run on ({', '.join(c1)})")
    print(f"{len(cands)} cached KIBA blocks over {MIN_POOL} compounds; "
          f"{pinned} cross-checked against PANEL_FAMILIES")
    print(f"panel of {len(panel)} at target overlap <= {OVERLAP_MAX}:")
    for b in panel:
        print(f"  {b['label']}  {b['key']:32} n={b['n']:4d} "
              f"rho={b['rho']:+.3f}  budget={budget_for(b['n'])}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "panel.json").write_text(json.dumps({
        "source": SOURCE.as_posix(), "potency": POTENCY,
        "scan": repo_relative(SCAN),
        "min_pool": MIN_POOL, "overlap_max": OVERLAP_MAX,
        "budget_fraction": BUDGET_FRACTION, "history": HISTORY,
        "repeats": REPEATS, "censoring": "kept",
        "permutation_scope": "history",
        "bindingdb_coupling_range": [lo, hi],
        "bindingdb_c1_families": c1,
        "pins_checked": pinned,
        "blocks": [{k: v for k, v in b.items() if k != "targets"}
                   for b in panel],
    }, indent=2), encoding="utf-8")

    cells = plan(panel, set(args.only) if args.only else None)
    todo = [c for c in cells if not c[1].exists()]
    print(f"\n{len(cells)} cells, {len(cells) - len(todo)} present, "
          f"{len(todo)} to run")
    if args.dry_run:
        for _, path, label in cells:
            print(f"  {'have' if path.exists() else 'RUN '}  {label}")
        return 0

    t0 = time.time()
    for i, (argv_, path, label) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {label}", flush=True)
        started = time.time()
        result = subprocess.run(argv_, cwd=ROOT)
        if result.returncode != 0:
            raise SystemExit(f"{label} failed with {result.returncode}")
        print(f"  {label} done in {time.time() - started:.0f}s", flush=True)
    print(f"\n{len(todo)} cells in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
