"""Does requiring all four targets bias the measured relatedness? (Review 2.3)

    python scripts/pairwise_complete_audit.py --fetch     # once, to fill the cache
    python scripts/pairwise_complete_audit.py

THE ASK. Review 2 point 3: "The experiments require compounds to have
measurements across all four targets. This may introduce selection bias and
affect the estimated relationships between target activities. A comparison with
correlations calculated from pairwise-complete measurements would help assess
this issue."

WHY IT IS NOT A HYGIENE CHECK. The relatedness the campaign reports is a
complete-case quantity. `scripts/family_table.py` takes the median of the six
within-family Spearman correlations on the fully observed block, and Review 1
leans on that number. `scripts/transfer_slope.py` takes rhobar(t), the mean
Spearman of a target against the other three on the same block, and regresses
the per-target gain on it. If the complete-case filter moves those
correlations, the dose-response slope is a slope against a biased predictor.

THE SOURCE PROBLEM, AND WHAT THIS SCRIPT DOES INSTEAD. The blocks under
data/bindingdb/ are already complete-case: `build_block` pivots the TDC
BindingDB IC50 dump and calls `.dropna()`, so a compound measured on three of
the four targets leaves no trace in them. Recovering the partially observed
matrix needs the dump, which is 839 MB, gitignored as a regenerable cache, and
absent here; Harvard Dataverse was returning a maintenance redirect when this
was written, so it could not be re-fetched. REVISION.md response 2.3 records the
same obstacle and reports no pairwise estimates because of it.

This script takes the other route to the same matrix. BindingDB's own REST
service returns every measurement for a UniProt id, partially observed compounds
included, so the 28 targets of the seven campaign families are pulled directly
and BOTH arms are derived from that single pull:

    complete-case      compounds measured on all four targets of the family
    pairwise-complete  per target pair, every compound measured on both

Deriving both arms from one snapshot is what makes the contrast interpretable.
It is NOT the paper's snapshot: BindingDB has grown since the dump was cut, so
counts here exceed the committed blocks. `fidelity()` reports, per family, how
much of the committed block this reconstruction recovers and how far the shared
values agree, which is what licenses reading the contrast as the paper's.

WHICH FILTER IS WHICH. Two different filters are in play and must not be
confused. The completeness filter is the reviewer's subject. The censoring
filter (`drop_censored`) removes compounds sitting on an assay reporting
ceiling, and on the JAK block it alone keeps 904 of 1,563. The primary contrast
holds censoring FIXED -- the project's own `drop_censored` runs inside both arms
-- and varies only completeness, so the difference is attributable to the thing
the reviewer asked about. The uncensored variant is carried alongside to show
the two filters are not doing each other's work.

INFERENCE. Pairs within a family share a library and a pool, so the 42 pairs are
not 42 independent observations. Intervals for the per-pair difference come from
a cluster bootstrap over the seven families, the same resampling unit
transfer_slope.py uses. The family-level signed-rank test is reported with its
method named and its exact two-sided floor of 0.015625 at n = 7; if the
differences carry a tie or a zero the exact test does not apply and the script
says which test it used instead.

Writes results/pairwise_complete_audit.json,
       report/generated/macros_pairwise.tex,
       report/generated/table_pairwise.tex
"""

from __future__ import annotations

import os
# Two campaign sweeps may be running; do not oversubscribe BLAS, as
# crossed_auxiliary.py and transfer_slope.py do for the same reason.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import itertools
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from dense_block_campaign import FAMILIES  # noqa: E402
from dense_block_h1 import build_block, drop_censored  # noqa: E402
import transfer_slope as ts  # noqa: E402

REST_DIR = ROOT / "data" / "cache" / "bindingdb_rest"
GEN = ROOT / "report" / "generated"
OUT_JSON = ROOT / "results" / "pairwise_complete_audit.json"

#: The seven families the crossed campaign ran, in the order summarize_crossed
#: _auxiliary.BUDGETS fixes. Cathepsin is one of them and stays in every
#: analysis, including any it weakens.
CAMPAIGN = ("cathepsin", "cyp", "dpp", "hdac", "jak", "mmp", "pi3k")

#: Same pile-up threshold drop_censored defaults to, named here so both arms
#: are visibly passed the same value.
PILE_FRAC = 0.02

SEED = ts.SEED
B_CLUSTER = ts.B_CLUSTER

REST_URL = ("https://bindingdb.org/rest/getLigandsByUniprots"
            "?uniprot={uniprot}&cutoff=100000000&response=application/json")
#: BindingDB returns an empty body rather than an error when it throttles, so
#: a short body is a retry, not a result.
MIN_BODY_BYTES = 1000
FETCH_PAUSE_S = 12.0

#: Leading inequality on a censored reading, e.g. ">10000". The TDC dump keeps
#: the number and drops the qualifier -- that is why drop_censored finds a
#: pile-up at pIC50 exactly 5.00 -- so the same convention is used here.
QUALIFIER = re.compile(r"^[<>~=\s]+")


def uniprots() -> dict[str, tuple[str, str]]:
    """UniProt id -> (family, target label), over the seven campaign families."""
    out: dict[str, tuple[str, str]] = {}
    for fam in CAMPAIGN:
        for up, label in FAMILIES[fam].items():
            out[up] = (fam, label)
    return out


# ------------------------------------------------------------------- fetch

def fetch(force: bool = False, pause: float = FETCH_PAUSE_S) -> dict[str, int]:
    """Cache one BindingDB REST response per UniProt id.

    Throttling shows up as HTTP 200 with an empty body, so a short response is
    retried rather than cached. Nothing here is a campaign; it is a few MB per
    target off a public service.
    """
    REST_DIR.mkdir(parents=True, exist_ok=True)
    sizes: dict[str, int] = {}
    todo = list(uniprots())
    for attempt in range(1, 5):
        pending = [u for u in todo
                   if force or not (REST_DIR / f"{u}.json").exists()
                   or (REST_DIR / f"{u}.json").stat().st_size <= MIN_BODY_BYTES]
        if not pending:
            break
        for up in pending:
            req = urllib.request.Request(
                REST_URL.format(uniprot=up),
                headers={"User-Agent": "research-client/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    body = r.read()
            except Exception as exc:  # noqa: BLE001 - report and retry
                print(f"    attempt {attempt} {up}: {type(exc).__name__}")
                body = b""
            if len(body) > MIN_BODY_BYTES:
                (REST_DIR / f"{up}.json").write_bytes(body)
                print(f"    attempt {attempt} {up}: {len(body):,} bytes")
            else:
                print(f"    attempt {attempt} {up}: throttled, will retry")
            time.sleep(pause)
    missing = [u for u in todo
               if not (REST_DIR / f"{u}.json").exists()
               or (REST_DIR / f"{u}.json").stat().st_size <= MIN_BODY_BYTES]
    if missing:
        raise SystemExit(f"BindingDB did not return {len(missing)} targets: "
                         f"{', '.join(missing)}. Re-run with --fetch later.")
    for up in todo:
        sizes[up] = (REST_DIR / f"{up}.json").stat().st_size
    return sizes


# ------------------------------------------------------------------ parsing

_CANON: dict[str, str | None] = {}


def canonical(smiles: str) -> str | None:
    """RDKit canonical SMILES, memoised.

    BindingDB returns CXSMILES -- "...C(C)C |r|" -- whose extension carries
    enhanced stereo flags. Only the structure part is kept, so the same compound
    reaching two targets through two papers lands on one key.
    """
    if smiles in _CANON:
        return _CANON[smiles]
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles.split(" |")[0])
    _CANON[smiles] = Chem.MolToSmiles(mol) if mol is not None else None
    return _CANON[smiles]


#: A pull for one UniProt id also returns the other chains of any entry that
#: contains it, named by their own protein. Those rows are measurements on a
#: DIFFERENT protein and must not be relabelled as the queried one: the pull for
#: HDAC2 is only 61% HDAC2, and 3,037 of its rows are HDAC1 readings, which
#: would contaminate the HDAC1-HDAC2 correlation with shared measurements and
#: push it toward 1. The queried protein is the modal name in every one of the
#: 28 pulls, by a wide margin, so that is the row filter.
MIN_MODAL_SHARE = 0.55


def modal_query(rows: list[dict]) -> tuple[str, float]:
    """The queried protein's own name, and what share of the pull it holds."""
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["query"]] = counts.get(r["query"], 0) + 1
    name = max(counts, key=lambda k: counts[k])
    return name, counts[name] / len(rows)


def long_table(fam: str, *, chain_filter: bool = True) -> tuple[pd.DataFrame, dict]:
    """Every IC50 reading for one family: canonical SMILES, target, pIC50.

    Keeps the dump's conventions so the two sources stay comparable: IC50 only
    (not Ki or EC50, which the TDC bindingdb_ic50 dump does not carry), the
    numeric part of a censored reading, 0 < Y < 1e9 nM, and pIC50 = 9 - log10 Y.
    """
    recs: list[tuple[str, str, float]] = []
    prov: dict[str, dict] = {}
    for up, label in FAMILIES[fam].items():
        path = REST_DIR / f"{up}.json"
        if not path.exists() or path.stat().st_size <= MIN_BODY_BYTES:
            raise SystemExit(
                f"{path} missing. Run `python scripts/pairwise_complete_audit.py "
                "--fetch` once; it caches one BindingDB REST response per target.")
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc[next(iter(doc))]["affinities"]
        name, share = modal_query(rows)
        assert share >= MIN_MODAL_SHARE, (
            f"{up}/{label}: modal protein {name!r} holds only {share:.1%} of the "
            "pull; the queried protein can no longer be identified by majority")
        prov[label] = {"uniprot": up, "protein": name, "modal_share": share,
                       "rows_returned": len(rows)}
        for r in rows:
            if chain_filter and r["query"] != name:
                continue
            if r["affinity_type"] != "IC50":
                continue
            try:
                y = float(QUALIFIER.sub("", r["affinity"].strip()))
            except (ValueError, KeyError):
                continue
            if not (0.0 < y < 1e9):
                continue
            can = canonical(r["smile"])
            if can is None:
                continue
            recs.append((can, label, 9.0 - math.log10(y)))
    if not recs:
        raise SystemExit(f"{fam}: no IC50 rows parsed")
    names = [d["protein"] for d in prov.values()]
    assert len(set(names)) == len(names), (
        f"{fam}: two targets resolved to the same protein name, {names}; the "
        "pulls would share rows")
    return pd.DataFrame(recs, columns=["smiles", "target", "p"]), prov


def wide_matrix(fam: str, *, chain_filter: bool = True) -> tuple[pd.DataFrame, dict]:
    """Partially observed compound x target matrix, median over replicates.

    Median rather than mean, for the reason build_block gives: BindingDB carries
    the same pair from many papers and a mean lets one mis-keyed order of
    magnitude move a compound.
    """
    df, prov = long_table(fam, chain_filter=chain_filter)
    wide = df.groupby(["smiles", "target"]).p.median().unstack()
    targets = [t for t in FAMILIES[fam].values() if t in wide.columns]
    return wide[targets], prov


# ----------------------------------------------------------------- the arms

#: Below this many rows the pile-up rule stops meaning what it says: the
#: threshold is pile_frac * n, so at n = 14 a value needs only 0.28 occurrences
#: to count as a spike and every distinct reading is "censored". Real pair
#: samples here run from a few hundred to eleven thousand, so the rule is only
#: ever applied where it discriminates.
MIN_PILE_SAMPLE = int(math.ceil(2.0 / PILE_FRAC))


def censored_pair(frame: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """The project's own censoring filter, applied to one pair's sample.

    `drop_censored` is called rather than reimplemented, so the pile-up rule in
    both arms is the one the campaign used, at the same pile_frac.

    A filter that empties its own sample is a defect, not a result, so the two
    ways that happens are refused here rather than propagated as a NaN
    correlation: a sample too small for the rule to discriminate, and a filter
    that removed everything.
    """
    sub = frame[[a, b]].dropna()
    if len(sub) < MIN_PILE_SAMPLE:
        return sub
    kept, _piles = drop_censored(sub, [a, b], pile_frac=PILE_FRAC, verbose=False)
    assert len(kept) > 0, (
        f"the censoring filter emptied the {a}/{b} sample of {len(sub)}; "
        "that is a defect in the filter's application, not a measurement")
    return kept


def rho(frame: pd.DataFrame, a: str, b: str) -> float:
    """Spearman, the statistic family_table.py and transfer_slope.py both use."""
    if len(frame) < 3:
        return float("nan")
    if frame[a].std() < 1e-15 or frame[b].std() < 1e-15:
        return float("nan")
    return float(spearmanr(frame[a], frame[b]).statistic)


def family_arms(fam: str, *, chain_filter: bool = True) -> dict:
    """Both arms for one family, per pair, with and without the censoring filter.

    complete-case here is the reconstruction's own four-target intersection, not
    the committed CSV, so that the only difference between the arms is which
    compounds enter -- not which snapshot they came from.
    """
    wide, prov = wide_matrix(fam, chain_filter=chain_filter)
    targets = list(wide.columns)
    complete = wide.dropna()
    pairs = []
    for a, b in itertools.combinations(targets, 2):
        cc_raw = complete[[a, b]]
        pw_raw = wide[[a, b]].dropna()
        cc = censored_pair(complete, a, b)
        pw = censored_pair(wide, a, b)
        pairs.append({
            "a": a, "b": b,
            "n_complete": int(len(cc)), "rho_complete": rho(cc, a, b),
            "n_pairwise": int(len(pw)), "rho_pairwise": rho(pw, a, b),
            "n_complete_raw": int(len(cc_raw)),
            "rho_complete_raw": rho(cc_raw, a, b),
            "n_pairwise_raw": int(len(pw_raw)),
            "rho_pairwise_raw": rho(pw_raw, a, b),
        })
    for p in pairs:
        p["delta"] = p["rho_pairwise"] - p["rho_complete"]
        p["delta_raw"] = p["rho_pairwise_raw"] - p["rho_complete_raw"]
        p["retention"] = p["n_complete"] / p["n_pairwise"] if p["n_pairwise"] else float("nan")
    measured_any = int(len(wide))
    measured_two = int((wide.notna().sum(axis=1) >= 2).sum())
    return {
        "family": fam, "targets": targets,
        "provenance": prov,
        "n_union": measured_any,
        "n_at_least_two": measured_two,
        "n_complete_raw": int(len(complete)),
        "n_complete": int(len(drop_censored(complete, targets,
                                            pile_frac=PILE_FRAC,
                                            verbose=False)[0])),
        "per_target_measured": {t: int(wide[t].notna().sum()) for t in targets},
        "retention_of_union": len(complete) / measured_any if measured_any else float("nan"),
        "retention_of_pairable": len(complete) / measured_two if measured_two else float("nan"),
        "pairs": pairs,
    }


def rhobar(pairs: list[dict], targets: list[str], key: str) -> dict[str, float]:
    """rhobar(t): mean correlation of t against the other three.

    The same reduction transfer_slope.predictor() applies, so substituting the
    pairwise-complete correlations changes the sample behind each pair and
    nothing else about how the predictor is formed.
    """
    out: dict[str, float] = {}
    for t in targets:
        vals = [p[key] for p in pairs if t in (p["a"], p["b"])]
        assert len(vals) == len(targets) - 1, (t, len(vals))
        out[t] = ts.fmean(vals)
    return out


# ------------------------------------------------------------- the bridge

def fidelity(fam: str, wide: pd.DataFrame) -> dict:
    """How much of the committed block this reconstruction recovers.

    Without this the contrast would be a statement about a BindingDB pull, not
    about the paper's pool. Recovery is the share of the committed block's
    compounds that reappear in the reconstruction's four-target intersection;
    agreement is the absolute pIC50 difference on the compounds they share.
    """
    block, _path = build_block(FAMILIES[fam])
    targets = [t for t in FAMILIES[fam].values() if t in block.columns]
    block = block.copy()
    block["key"] = [canonical(s) for s in block.smiles]
    block = block.dropna(subset=["key"])
    complete = wide.dropna()
    shared = sorted(set(block.key) & set(complete.index))
    if shared:
        lhs = block.drop_duplicates("key").set_index("key").loc[shared, targets]
        rhs = complete.loc[shared, targets]
        diff = np.abs(lhs.to_numpy(float) - rhs.to_numpy(float))
        agree = {"median": float(np.median(diff)),
                 "p95": float(np.percentile(diff, 95)),
                 "max": float(diff.max())}
    else:
        agree = {"median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "n_block": int(len(block)),
        "n_recovered": len(shared),
        "recovery": len(shared) / len(block) if len(block) else float("nan"),
        "n_reconstructed_complete": int(len(complete)),
        "value_abs_diff": agree,
    }


def bridge(bar_cc: dict[str, float]) -> dict:
    """Reconstruction's complete-case rhobar against the published one.

    Compound recovery says the two pools overlap; this says whether they carry
    the same predictor, which is what the slope actually consumes. The gap here
    is a snapshot-and-curation gap, NOT the completeness effect, and the report
    has to keep the two apart: it is the larger of the two.
    """
    pub_path = ROOT / "results" / "transfer_slope.json"
    if not pub_path.exists():
        return {"available": False}
    pub = {r["target"]: r["rho"]
           for r in json.loads(pub_path.read_text(encoding="utf-8"))["rows"]}
    shared = sorted(set(pub) & set(bar_cc))
    d = np.array([bar_cc[t] - pub[t] for t in shared])
    worst = shared[int(np.argmax(np.abs(d)))]
    return {
        "available": True, "n_targets": len(shared),
        "mean": float(d.mean()), "mean_abs": float(np.abs(d).mean()),
        "max_abs": float(np.abs(d).max()), "max_abs_target": worst,
        "published_rho_mean": float(np.mean([pub[t] for t in shared])),
        "per_target": {t: float(bar_cc[t] - pub[t]) for t in shared},
        "published_min_target": min(pub, key=lambda t: pub[t]),
        "published_min": float(min(pub.values())),
        "reconstruction_at_published_min": float(
            bar_cc[min(pub, key=lambda t: pub[t])]),
    }


# -------------------------------------------------------------- inference

def cluster_ci(values: np.ndarray, groups: np.ndarray, *, b: int = B_CLUSTER,
               seed: int = SEED) -> dict:
    """Percentile interval for a mean, resampling FAMILIES with replacement.

    Pairs inside a family share a library, a pool and a censoring pattern, so
    the family is the resampling unit here exactly as it is in
    transfer_slope.cluster_bootstrap.
    """
    rng = np.random.default_rng(seed)
    fams = list(np.unique(groups))
    idx_by_fam = {f: np.flatnonzero(groups == f) for f in fams}
    draws = []
    for _ in range(b):
        pick = rng.choice(len(fams), size=len(fams), replace=True)
        idx = np.concatenate([idx_by_fam[fams[p]] for p in pick])
        draws.append(float(np.mean(values[idx])))
    a = np.asarray(draws)
    return {"mean": float(np.mean(values)),
            "ci_low": float(np.percentile(a, 2.5)),
            "ci_high": float(np.percentile(a, 97.5)),
            "draws": int(a.size)}


def signed_rank(values: np.ndarray) -> dict:
    """Two-sided signed-rank on the seven family means, with its method named.

    An exact p quoted for a vector carrying a tie or a zero is wrong, so the
    vector is inspected first and the fallback is reported as the fallback.
    """
    v = np.asarray(values, dtype=float)
    zeros = int((v == 0).sum())
    _, counts = np.unique(np.abs(v), return_counts=True)
    ties = int((counts > 1).sum())
    exact_ok = zeros == 0 and ties == 0
    method = "exact" if exact_ok else "auto"
    res = wilcoxon(v, alternative="two-sided", method=method,
                   zero_method="wilcox")
    return {
        "n": int(v.size), "p": float(res.pvalue), "statistic": float(res.statistic),
        "method": "exact signed-rank" if exact_ok else
                  "signed-rank, normal approximation (ties or zeros present)",
        "zeros": zeros, "tied_absolute_values": ties,
        "exact_two_sided_floor": 2.0 / 2 ** int(v.size),
        "floor_applies": exact_ok,
    }


def slope_refit(rhobar_by_target: dict[str, float], label: str) -> dict:
    """Refit the relatedness slope against a substituted predictor.

    Everything but the predictor comes from transfer_slope: the outcome
    construction, the OLS, the family-clustered wild bootstrap and the cluster
    bootstrap, including the structure proxy its published fit controls on. Only
    rhobar changes, which is the point.
    """
    rows = []
    cv = ts.structure_cv()
    for fam in CAMPAIGN:
        targets, _vals, _name = ts.family_pool(fam)
        out = ts.outcomes(fam, targets)
        for t in targets:
            rows.append({"family": fam, "target": t,
                         "rho": float(rhobar_by_target[t]),
                         "pair": out[t]["pair"], "total": out[t]["total"],
                         "structure_cv": float(cv[t])})
    x = np.array([r["rho"] for r in rows])
    y = np.array([r["pair"] for r in rows])
    y2 = np.array([r["total"] for r in rows])
    g = np.array([r["family"] for r in rows])
    sx = np.array([r["structure_cv"] for r in rows])
    rho_mean = float(np.mean(x))
    b0, b1 = ts.ols(x, y)
    b0t, b1t = ts.ols(x, y2)
    wb = ts.wild_cluster_p(x, y, g)
    wbt = ts.wild_cluster_p(x, y2, g)
    boot = ts.cluster_bootstrap(x, y, y2, g, rho_mean, sx=sx)
    lofo = {}
    for fam in CAMPAIGN:
        m = g != fam
        lofo[fam] = ts.ols(x[m], y2[m])[1]
    return {
        "predictor": label,
        "n_targets": len(rows), "n_families": len(CAMPAIGN),
        "rho_mean": rho_mean, "rho_min": float(x.min()), "rho_max": float(x.max()),
        "rho_argmin": rows[int(np.argmin(x))]["target"],
        "rho_argmax": rows[int(np.argmax(x))]["target"],
        "pair": {"intercept": b0, "slope": b1,
                 "ci": [boot["b1"]["ci_low"], boot["b1"]["ci_high"]],
                 "wild_p": wb["p"], "wild_floor": wb["p_floor"]},
        "total": {"intercept": b0t, "slope": b1t,
                  "ci": [boot["b1_total"]["ci_low"], boot["b1_total"]["ci_high"]],
                  "wild_p": wbt["p"], "wild_floor": wbt["p_floor"]},
        "within_family_slope_pair": ts.within_slope(x, y, g),
        "leave_one_family_out_total": lofo,
        "lofo_total_min": float(min(lofo.values())),
        "lofo_total_max": float(max(lofo.values())),
        "lofo_total_all_positive": bool(min(lofo.values()) > 0),
        "rows": rows,
    }


# ----------------------------------------------------------------- reporting

def build(*, chain_filter: bool = True) -> dict:
    families = {}
    wides = {}
    for fam in CAMPAIGN:
        wides[fam], _prov = wide_matrix(fam, chain_filter=chain_filter)
        families[fam] = family_arms(fam, chain_filter=chain_filter)
        families[fam]["fidelity"] = fidelity(fam, wides[fam])

    pair_rows = [dict(p, family=f) for f in CAMPAIGN for p in families[f]["pairs"]]
    delta = np.array([p["delta"] for p in pair_rows])
    delta_raw = np.array([p["delta_raw"] for p in pair_rows])
    groups = np.array([p["family"] for p in pair_rows])

    per_family_delta = np.array(
        [ts.fmean([p["delta"] for p in families[f]["pairs"]]) for f in CAMPAIGN])

    # The two summaries the manuscript consumes.
    med_cc, med_pw, bar_cc, bar_pw = {}, {}, {}, {}
    for fam in CAMPAIGN:
        d = families[fam]
        med_cc[fam] = float(np.median([p["rho_complete"] for p in d["pairs"]]))
        med_pw[fam] = float(np.median([p["rho_pairwise"] for p in d["pairs"]]))
        bar_cc.update(rhobar(d["pairs"], d["targets"], "rho_complete"))
        bar_pw.update(rhobar(d["pairs"], d["targets"], "rho_pairwise"))

    med_delta = np.array([med_pw[f] - med_cc[f] for f in CAMPAIGN])
    bar_delta = np.array([bar_pw[t] - bar_cc[t] for t in bar_cc])
    bar_groups = np.array([f for f in CAMPAIGN for _ in families[f]["targets"]])

    published = slope_refit(bar_cc, "complete-case rhobar (reconstruction)")
    recomputed = slope_refit(bar_pw, "pairwise-complete rhobar")

    res = {
        "ask": "Review 2, point 3, first half: pairwise-complete comparison",
        "specification": ("rows restricted to the queried protein"
                          if chain_filter else
                          "every row the pull returns, complex partners included"),
        "chain_filter": chain_filter,
        "source": "BindingDB REST getLigandsByUniprots, cached under "
                  "data/cache/bindingdb_rest/",
        "source_note": "Not the TDC snapshot the campaign blocks were cut from; "
                       "both arms come from this one pull, and fidelity[] "
                       "reports recovery of the committed blocks.",
        "correlation_statistic": "Spearman, as family_table.py and "
                                 "transfer_slope.py both use",
        "censoring": f"drop_censored at pile_frac={PILE_FRAC} inside BOTH arms",
        "n_families": len(CAMPAIGN), "n_pairs": len(pair_rows),
        "n_targets": len(bar_cc),
        "families": families,
        "per_pair_delta": {
            "censored": cluster_ci(delta, groups),
            "uncensored": cluster_ci(delta_raw, groups),
            "min": float(delta.min()), "max": float(delta.max()),
            "n_negative": int((delta < 0).sum()),
            "n_positive": int((delta > 0).sum()),
            "signed_rank_families": signed_rank(per_family_delta),
            "per_family_mean": {f: float(v) for f, v in zip(CAMPAIGN, per_family_delta)},
        },
        "family_median_rho": {
            "complete_case": med_cc, "pairwise_complete": med_pw,
            "delta": {f: float(v) for f, v in zip(CAMPAIGN, med_delta)},
            "cluster": cluster_ci(med_delta, np.array(CAMPAIGN)),
            "signed_rank": signed_rank(med_delta),
        },
        "target_rhobar": {
            "complete_case": bar_cc, "pairwise_complete": bar_pw,
            "delta": {t: float(bar_pw[t] - bar_cc[t]) for t in bar_cc},
            "cluster": cluster_ci(bar_delta, bar_groups),
            "signed_rank_families": signed_rank(np.array(
                [ts.fmean([bar_pw[t] - bar_cc[t] for t in families[f]["targets"]])
                 for f in CAMPAIGN])),
        },
        "slope": {"complete_case": published, "pairwise_complete": recomputed,
                  "published_total_slope": 30.27819757606817,
                  "published_total_wild_p": 0.046875,
                  "published_pair_slope": 29.621763677796615},
        "bridge_to_published_predictor": bridge(bar_cc),
    }
    res["slope"]["total_slope_shift"] = (recomputed["total"]["slope"]
                                         - published["total"]["slope"])
    res["slope"]["pair_slope_shift"] = (recomputed["pair"]["slope"]
                                        - published["pair"]["slope"])
    return res


def emit(res: dict) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

    d = res["per_pair_delta"]["censored"]
    md = res["family_median_rho"]
    tb = res["target_rhobar"]
    cc = res["slope"]["complete_case"]
    pw = res["slope"]["pairwise_complete"]
    sr = res["per_pair_delta"]["signed_rank_families"]
    ret = [res["families"][f]["retention_of_pairable"] for f in CAMPAIGN]
    rec = [res["families"][f]["fidelity"]["recovery"] for f in CAMPAIGN]
    agree = max(res["families"][f]["fidelity"]["value_abs_diff"]["median"]
                for f in CAMPAIGN)

    def ci(o, dd=3):
        return f"[{o['ci_low']:+.{dd}f},{o['ci_high']:+.{dd}f}]"

    L = ["% Generated by scripts/pairwise_complete_audit.py; do not edit.",
         f"\\newcommand{{\\pwcFamilies}}{{{res['n_families']}}}",
         f"\\newcommand{{\\pwcPairs}}{{{res['n_pairs']}}}",
         f"\\newcommand{{\\pwcTargets}}{{{res['n_targets']}}}",
         f"\\newcommand{{\\pwcCoverage}}{{{res['n_families']} families, "
         f"{res['n_pairs']} target pairs, {res['n_targets']} targets}}",
         f"\\newcommand{{\\pwcRetentionMin}}{{${100 * min(ret):.1f}\\%$}}",
         f"\\newcommand{{\\pwcRetentionMax}}{{${100 * max(ret):.1f}\\%$}}",
         f"\\newcommand{{\\pwcRecoveryMin}}{{${100 * min(rec):.1f}\\%$}}",
         f"\\newcommand{{\\pwcValueAgreement}}{{${agree:.3f}$}}",
         f"\\newcommand{{\\pwcPairDelta}}{{${d['mean']:+.3f}$}}",
         f"\\newcommand{{\\pwcPairDeltaCi}}{{{ci(d)}}}",
         f"\\newcommand{{\\pwcPairDeltaMin}}"
         f"{{${res['per_pair_delta']['min']:+.3f}$}}",
         f"\\newcommand{{\\pwcPairDeltaMax}}"
         f"{{${res['per_pair_delta']['max']:+.3f}$}}",
         f"\\newcommand{{\\pwcPairDeltaNegative}}"
         f"{{{res['per_pair_delta']['n_negative']}}}",
         f"\\newcommand{{\\pwcSignedRankP}}{{${sr['p']:.6f}$}}",
         f"\\newcommand{{\\pwcSignedRankMethod}}{{{sr['method']}}}",
         f"\\newcommand{{\\pwcSignedRankFloor}}"
         f"{{${sr['exact_two_sided_floor']:.6f}$}}",
         f"\\newcommand{{\\pwcMedianDelta}}{{${md['cluster']['mean']:+.3f}$}}",
         f"\\newcommand{{\\pwcMedianDeltaCi}}{{{ci(md['cluster'])}}}",
         f"\\newcommand{{\\pwcRhobarDelta}}{{${tb['cluster']['mean']:+.3f}$}}",
         f"\\newcommand{{\\pwcRhobarDeltaCi}}{{{ci(tb['cluster'])}}}",
         f"\\newcommand{{\\pwcRhobarCc}}{{${cc['rho_mean']:.3f}$}}",
         f"\\newcommand{{\\pwcRhobarPw}}{{${pw['rho_mean']:.3f}$}}",
         f"\\newcommand{{\\pwcSlopeCc}}{{${cc['total']['slope']:+.2f}$}}",
         f"\\newcommand{{\\pwcSlopeCcCi}}"
         f"{{[{cc['total']['ci'][0]:+.2f},{cc['total']['ci'][1]:+.2f}]}}",
         # Six places, not four. Both arms land on the wild bootstrap's two
         # sided floor of 2/128, and 0.015625 set to 0.0156 beside that floor
         # reads as a gap that rounding invented.
         f"\\newcommand{{\\pwcSlopeCcP}}{{${cc['total']['wild_p']:.6f}$}}",
         f"\\newcommand{{\\pwcSlopePw}}{{${pw['total']['slope']:+.2f}$}}",
         f"\\newcommand{{\\pwcSlopePwCi}}"
         f"{{[{pw['total']['ci'][0]:+.2f},{pw['total']['ci'][1]:+.2f}]}}",
         f"\\newcommand{{\\pwcSlopePwP}}{{${pw['total']['wild_p']:.6f}$}}",
         f"\\newcommand{{\\pwcSlopeWildFloor}}"
         f"{{${pw['total']['wild_floor']:.6f}$}}",
         f"\\newcommand{{\\pwcSlopeShift}}"
         f"{{${res['slope']['total_slope_shift']:+.2f}$}}",
         f"\\newcommand{{\\pwcSlopePublished}}"
         f"{{${res['slope']['published_total_slope']:+.2f}$}}",
         f"\\newcommand{{\\pwcLofoMin}}{{${pw['lofo_total_min']:+.2f}$}}",
         f"\\newcommand{{\\pwcLofoMax}}{{${pw['lofo_total_max']:+.2f}$}}",
         ]
    s = res.get("sensitivity_complex_partners_kept")
    if s:
        L += [f"\\newcommand{{\\pwcAltPairDelta}}"
              f"{{${s['per_pair_delta']['mean']:+.3f}$}}",
              f"\\newcommand{{\\pwcAltPairDeltaCi}}{{{ci(s['per_pair_delta'])}}}",
              f"\\newcommand{{\\pwcAltSlopeCc}}"
              f"{{${s['slope_complete_case']['slope']:+.2f}$}}",
              f"\\newcommand{{\\pwcAltSlopePw}}"
              f"{{${s['slope_pairwise_complete']['slope']:+.2f}$}}"]
    br = res.get("bridge_to_published_predictor", {})
    if br.get("available"):
        L += [f"\\newcommand{{\\pwcBridgeMeanAbs}}{{${br['mean_abs']:.3f}$}}",
              f"\\newcommand{{\\pwcBridgeMaxAbs}}{{${br['max_abs']:.3f}$}}",
              f"\\newcommand{{\\pwcBridgeMaxTarget}}{{{br['max_abs_target']}}}",
              f"\\newcommand{{\\pwcPublishedMinTarget}}"
              f"{{{br['published_min_target']}}}",
              f"\\newcommand{{\\pwcPublishedMin}}{{${br['published_min']:+.3f}$}}",
              f"\\newcommand{{\\pwcPublishedMinNow}}"
              f"{{${br['reconstruction_at_published_min']:+.3f}$}}"]
    (GEN / "macros_pairwise.tex").write_text("\n".join(L) + "\n",
                                             encoding="utf-8")

    T = ["% Generated by scripts/pairwise_complete_audit.py; do not edit.",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Family & All four & Per pair, median & $\tilde\rho$ complete & "
         r"$\tilde\rho$ pairwise & $\Delta\tilde\rho$ \\", r"\midrule"]
    for fam in CAMPAIGN:
        f = res["families"][fam]
        npw = int(np.median([p["n_pairwise"] for p in f["pairs"]]))
        T.append(rf"{fam.upper()} & {f['n_complete']:,} & {npw:,} & "
                 rf"${md['complete_case'][fam]:+.3f}$ & "
                 rf"${md['pairwise_complete'][fam]:+.3f}$ & "
                 rf"${md['delta'][fam]:+.3f}$ \\")
    T += [r"\midrule",
          rf"Mean over the {len(CAMPAIGN)} families & & & & & "
          rf"${md['cluster']['mean']:+.3f}$ \\",
          r"\bottomrule", r"\end{tabular}%"]
    (GEN / "table_pairwise.tex").write_text("\n".join(T) + "\n",
                                            encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true",
                    help="cache the BindingDB REST responses, then continue")
    ap.add_argument("--force", action="store_true",
                    help="re-fetch even if cached")
    args = ap.parse_args()
    if args.fetch or args.force:
        print("[0] BindingDB REST")
        fetch(force=args.force)
    res = build(chain_filter=True)
    # The pull for one UniProt also returns the other chains of any entry that
    # contains it. Dropping them is the faithful reading of "a measurement on
    # this target", but it is a choice, so the other reading is carried here as
    # a sensitivity rather than argued about.
    alt = build(chain_filter=False)
    res["sensitivity_complex_partners_kept"] = {
        "specification": alt["specification"],
        "per_pair_delta": alt["per_pair_delta"]["censored"],
        "signed_rank_families": alt["per_pair_delta"]["signed_rank_families"],
        "rhobar_delta": alt["target_rhobar"]["cluster"],
        "slope_complete_case": alt["slope"]["complete_case"]["total"],
        "slope_pairwise_complete": alt["slope"]["pairwise_complete"]["total"],
        "bridge_to_published_predictor": alt["bridge_to_published_predictor"],
        "retention_of_pairable": {f: alt["families"][f]["retention_of_pairable"]
                                  for f in CAMPAIGN},
    }

    print("\n[1] how severe is the complete-case filter")
    for fam in CAMPAIGN:
        f = res["families"][fam]
        print(f"    {fam:<10s} union {f['n_union']:>6,}  pairable "
              f"{f['n_at_least_two']:>6,}  all four {f['n_complete']:>5,}  "
              f"-> {100 * f['retention_of_pairable']:5.1f}% of pairable")

    print("\n[2] correlation, complete-case vs pairwise-complete")
    d = res["per_pair_delta"]["censored"]
    print(f"    per-pair delta mean {d['mean']:+.3f} "
          f"[{d['ci_low']:+.3f},{d['ci_high']:+.3f}] over "
          f"{res['n_pairs']} pairs, {res['n_families']} families")
    print(f"    range {res['per_pair_delta']['min']:+.3f} .. "
          f"{res['per_pair_delta']['max']:+.3f}; "
          f"{res['per_pair_delta']['n_negative']} of {res['n_pairs']} negative")
    sr = res["per_pair_delta"]["signed_rank_families"]
    print(f"    family signed-rank p {sr['p']:.6f} ({sr['method']}, "
          f"floor {sr['exact_two_sided_floor']:.6f})")

    print("\n[3] the summaries the manuscript consumes")
    md, tb = res["family_median_rho"], res["target_rhobar"]
    print(f"    median pairwise rho : delta {md['cluster']['mean']:+.3f} "
          f"[{md['cluster']['ci_low']:+.3f},{md['cluster']['ci_high']:+.3f}]")
    print(f"    rhobar (slope input): delta {tb['cluster']['mean']:+.3f} "
          f"[{tb['cluster']['ci_low']:+.3f},{tb['cluster']['ci_high']:+.3f}]")

    print("\n[4] the relatedness slope")
    cc, pw = res["slope"]["complete_case"], res["slope"]["pairwise_complete"]
    for name, s in (("complete-case", cc), ("pairwise-complete", pw)):
        print(f"    {name:<18s} total-gain slope {s['total']['slope']:+.2f} "
              f"[{s['total']['ci'][0]:+.2f},{s['total']['ci'][1]:+.2f}]  "
              f"wild p {s['total']['wild_p']:.4f}")
    print(f"    published (TDC snapshot) {res['slope']['published_total_slope']:+.2f}"
          f"  wild p {res['slope']['published_total_wild_p']:.4f}")

    print("\n[5] fidelity of the reconstruction to the committed blocks")
    for fam in CAMPAIGN:
        fd = res["families"][fam]["fidelity"]
        print(f"    {fam:<10s} recovered {fd['n_recovered']:>5,}/"
              f"{fd['n_block']:<5,} ({100 * fd['recovery']:5.1f}%)  "
              f"median |dpIC50| {fd['value_abs_diff']['median']:.4f}")
    br = res["bridge_to_published_predictor"]
    if br.get("available"):
        print(f"    rhobar vs published: mean {br['mean']:+.3f}  "
              f"mean|d| {br['mean_abs']:.3f}  max|d| {br['max_abs']:.3f} "
              f"({br['max_abs_target']})")
        print("    -> that gap is snapshot and curation, not completeness; "
              "keep the two apart.")

    print("\n[6] sensitivity: complex-partner rows kept")
    s = res["sensitivity_complex_partners_kept"]
    print(f"    per-pair delta {s['per_pair_delta']['mean']:+.3f} "
          f"[{s['per_pair_delta']['ci_low']:+.3f},"
          f"{s['per_pair_delta']['ci_high']:+.3f}]  "
          f"slope {s['slope_complete_case']['slope']:+.2f} -> "
          f"{s['slope_pairwise_complete']['slope']:+.2f}")

    emit(res)
    print(f"\nwrote {OUT_JSON.relative_to(ROOT)}, "
          f"{(GEN / 'macros_pairwise.tex').relative_to(ROOT)}, "
          f"{(GEN / 'table_pairwise.tex').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
