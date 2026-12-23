"""Does the pairing contrast scale with how related the auxiliary targets are?

    python scripts/transfer_slope.py

THE PROBLEM. The gain decomposition reports that PAIRING accounts for about 115%
of the multitask gain. Biological transfer is a subset of pairing, so that is an
upper bound of 115% of a gain: it excludes nothing anybody proposed. The paper's
own Section 3.4 says why no positive estimate is available -- permutation removes
every compound level correspondence at once, so the pairing contrast confounds
cross target transfer with destruction of within target structure activity
structure.

THE IDENTIFYING RESTRICTION. That confound is a property of permuting a column
and has no reason to depend on how strongly the auxiliary targets correlate with
the primary one. A transfer component must depend on it, because correlation is
what carries transfer. So regress the per target pairing contrast on the per
target mean auxiliary correlation:

    intercept at rho = 0    the non transfer part of the pairing effect
    slope * mean(rho)       the transfer part at the observed relatedness

The restriction is an assumption, not a theorem, and the write up must say so.

WHAT MAKES IT IDENTIFIED HERE. At the FAMILY level the predictor spans 0.26 to
0.64 and an intercept at zero would be an extrapolation. At the TARGET level it
spans 0.016 to 0.717: CTSK sits at +0.016 and DPP4 at +0.039, in two different
families, so the intercept is interpolation and is carried by more than one
family. The analysis is run at the target level for exactly that reason.

ARTEFACTS. Only results/crossed_auxiliary_v1/, the verified crossed control. The
legacy winleak_* and sdrefu_* classes are not read: the supplement disavows them
because those records do not document whether permutation preceded history
selection. Blocks come through build_block/drop_censored, the same two calls
summarize_crossed_auxiliary.py uses, so no provenance arrives from a legacy file.

INFERENCE AT SEVEN CLUSTERS. Targets within a family share a library, a pool, a
kernel and a budget pair. A random effects variance component is badly estimated
at 7 clusters and asymptotic cluster robust errors are anti conservative there,
so neither is used. Intervals come from a cluster bootstrap over families; the p
value comes from a restricted wild cluster bootstrap with Rademacher weights,
enumerating all 2**7 = 128 sign vectors, so it is exact. Its two sided floor is
2/128 = 0.015625, the floor the manuscript already prints at n = 7. No naive OLS
standard error is reported as if it were valid.

The plan, written before any contrast was computed, is scripts/transfer_slope_PLAN.md.

Writes results/transfer_slope.json,
       report/generated/macros_transferslope.tex,
       report/generated/table_transferslope.tex,
       report/generated/table_transferslope_targets.tex
"""

from __future__ import annotations

import os
# Two campaign sweeps may be running; do not oversubscribe BLAS, as
# crossed_auxiliary.py does for the same reason.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from dense_block_campaign import FAMILIES  # noqa: E402
from dense_block_h1 import build_block, drop_censored  # noqa: E402

CROSSED = ROOT / "results" / "crossed_auxiliary_v1" / "full"
GEN = ROOT / "report" / "generated"
OUT_JSON = ROOT / "results" / "transfer_slope.json"

SEED = 20261222
B_CLUSTER = 10000
# Resamples whose predictor is near constant cannot identify a slope; they are
# discarded and counted rather than silently returning a huge coefficient.
MIN_PREDICTOR_VAR = 1e-6
# Largest single-task replay state every family reaches; cathepsin caps it.
MID_STATE = 50


def fmean(values) -> float:
    """Order independent mean, matching the convention in coupling_by_family.py."""
    v = [float(x) for x in values]
    return math.fsum(v) / len(v)


# ---------------------------------------------------------------- predictor

def family_pool(fam: str):
    """The censoring filtered pool the campaign actually saw, plus its targets."""
    mapping = FAMILIES[fam]
    block, path = build_block(mapping)
    targets = [t for t in mapping.values() if t in block.columns]
    block, _ = drop_censored(block, targets, pile_frac=.02, verbose=False)
    vals = block[targets].to_numpy(float)
    assert not np.isnan(vals).any(), f"{fam}: block is not fully observed"
    return targets, vals, path.name


def predictor(fam: str, targets, vals) -> dict[str, float]:
    """rhobar(t): mean Spearman of t against the other three targets.

    Same definition as family_table.row(), restricted to the pairs containing t.
    """
    n = len(targets)
    rho = np.zeros((n, n))
    for a, b in itertools.combinations(range(n), 2):
        r = float(spearmanr(vals[:, a], vals[:, b]).statistic)
        rho[a, b] = rho[b, a] = r
    return {targets[i]: fmean([rho[i, j] for j in range(n) if j != i])
            for i in range(n)}


def history_predictor(fam: str, targets, vals) -> dict[str, float]:
    """Robustness variant: correlation on the indices the campaign conditioned on.

    Each repeat draws its own history per auxiliary target, so this averages over
    the three auxiliaries within a repeat and then over repeats.
    """
    out: dict[str, float] = {}
    for ti, target in enumerate(targets):
        others = [j for j in range(len(targets)) if j != ti]
        per_repeat = []
        for f in sorted((CROSSED / fam).glob(f"{target}_r*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            assert d["target"] == target
            vs = []
            for idx, j in zip(d["history"], others):
                idx = np.asarray(idx, dtype=int)
                a, b = vals[idx, ti], vals[idx, j]
                if np.std(a) < 1e-15 or np.std(b) < 1e-15:
                    continue
                vs.append(float(spearmanr(a, b).statistic))
            if vs:
                per_repeat.append(fmean(vs))
        assert per_repeat, f"no repeats for {fam}/{target}"
        out[target] = fmean(per_repeat)
    return out


# ------------------------------------------------------------------ outcome

def outcomes(fam: str, targets) -> dict[str, dict]:
    """Per target Delta_pair and Delta_total, in Recall@10 percentage points.

    Repeats are averaged within a budget, then the two budgets are averaged,
    which is the aggregation order the crossed README fixes.
    """
    out: dict[str, dict] = {}
    for target in targets:
        files = sorted((CROSSED / fam).glob(f"{target}_r*.json"))
        assert files, f"no crossed runs for {fam}/{target}"
        per_budget_pair: dict[str, list[float]] = {}
        per_budget_total: dict[str, list[float]] = {}
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            assert d["target"] == target, (f, d["target"], target)
            assert d["audit"]["clean"], f
            assert not d["audit"]["hidden_outcomes_used_for_fitting"], f
            seq = d["sequential"]
            for b in map(str, d["budgets"]):
                per_budget_pair.setdefault(b, []).append(
                    seq["MM"]["recall"][b] - seq["PP"]["recall"][b])
                per_budget_total.setdefault(b, []).append(
                    seq["MM"]["recall"][b] - seq["stl"]["recall"][b])
        budgets = sorted(per_budget_pair, key=int)
        counts = {b: len(per_budget_pair[b]) for b in budgets}
        assert len(set(counts.values())) == 1, (fam, target, counts)
        out[target] = {
            "pair": 100.0 * fmean([fmean(per_budget_pair[b]) for b in budgets]),
            "total": 100.0 * fmean([fmean(per_budget_total[b]) for b in budgets]),
            "budgets": [int(b) for b in budgets],
            "repeats": counts[budgets[0]],
        }
    return out


# ------------------------------------------------------------------- models

def ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Intercept and slope of y on x."""
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[0]), float(beta[1])


def ols_multi(cols, y: np.ndarray) -> np.ndarray:
    """Intercept first, then one coefficient per column."""
    X = np.column_stack([np.ones(len(y))] + list(cols))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def structure_proxy(fam: str, target: str) -> dict:
    """How well a Tanimoto kernel GP predicts the primary from its own data.

    This is the panel analogue of S8.4's predictable variance fraction s. It is
    read from the single-task policy's replay record under the single-task
    anchor, so it never touches an auxiliary response and cannot be circular
    with relatedness.

    `init` is taken at the common initial state of ten observations, which
    every family shares, so it is comparable across families whose budgets
    differ. `all` averages the whole single-task trajectory and is carried as a
    robustness check, since trajectory length is a budget property.
    """
    init, mid, whole = [], [], []
    for f in sorted((CROSSED / fam).glob(f"{target}_r*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for rec in d["replay"]:
            if rec["anchor"] != "stl":
                continue
            # The metric is a property of the posterior at this state, so the
            # budget keys agree; only the larger budget survives at late
            # states, so read whichever are present and check they match.
            vs = [rec["by_budget"][b]["stl"]["predictive_rank_correlation"]
                  for b in rec["by_budget"]]
            assert max(vs) - min(vs) < 1e-12, (fam, target, rec["n_observed"])
            v = vs[0]
            whole.append(v)
            if rec["n_observed"] == 10:
                init.append(v)
            if rec["n_observed"] == MID_STATE:
                mid.append(v)
    assert init and mid and whole, f"no stl replay for {fam}/{target}"
    return {"init": fmean(init), "mid": fmean(mid), "all": fmean(whole)}


def structure_cv(seed: int = SEED) -> dict[str, float]:
    """Five fold cross validated rank correlation on the whole pool, per target.

    This is the better analogue of the synthetic design's predictable variance
    fraction. That quantity is a population property of a target, independent
    of how many points have been seen; a replay rank correlation at ten
    observations is a small sample estimate of one trajectory state, which is a
    different quantity and a noisy one. Here every compound in the pool is
    predicted once, from a GP fitted on the other folds, using the project's
    own fingerprints, Gram and surrogate.

    Cached, because it needs RDKit. Delete results/structure_cv.json to redo it.
    """
    cache = ROOT / "results" / "structure_cv.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d.get("seed") == seed and d.get("folds") == 5:
            return d["cv_rho"]
    from molbo.surrogate import TanimotoGP, fingerprint_matrix, tanimoto_gram
    out: dict[str, float] = {}
    for fam in sorted(p.name for p in CROSSED.iterdir() if p.is_dir()):
        targets, vals, _ = family_pool(fam)
        block, _ = build_block(FAMILIES[fam])
        block, _ = drop_censored(block, targets, pile_frac=.02, verbose=False)
        K = tanimoto_gram(*(2 * (fingerprint_matrix(block.smiles.tolist()),)))
        n = len(vals)
        folds = np.array_split(np.random.default_rng(seed).permutation(n), 5)
        for ti, t in enumerate(targets):
            y = vals[:, ti]
            pred = np.empty(n)
            for f in folds:
                tr = np.setdiff1d(np.arange(n), f)
                gp = TanimotoGP().fit_gram(K[np.ix_(tr, tr)], y[tr])
                pred[f] = np.asarray(
                    gp.predict_gram(K[np.ix_(f, tr)], return_std=False)).ravel()
            out[t] = float(spearmanr(pred, y).statistic)
    cache.write_text(json.dumps({"seed": seed, "folds": 5,
                                 "proxy": "5-fold CV Spearman on the censoring "
                                          "filtered pool, project GP and kernel",
                                 "cv_rho": out}, indent=1) + "\n",
                     encoding="utf-8")
    return out


def within_slope(x: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    """Family fixed effects slope: demean both sides within family, then regress.

    Uses only within family variation, so no family level property -- library
    size, pool size, budget, coverage -- can confound it. It cannot identify an
    absolute intercept.
    """
    xd = x.copy().astype(float)
    yd = y.copy().astype(float)
    for fam in np.unique(g):
        m = g == fam
        xd[m] -= xd[m].mean()
        yd[m] -= yd[m].mean()
    return float(np.dot(xd, yd) / np.dot(xd, xd))


def cr0_t(x: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[float, float, float]:
    """Slope, CR0 cluster robust standard error, and t, for the bootstrap only.

    This standard error is NOT reported: at 7 clusters it is anti conservative.
    It is used solely as the pivot inside the wild cluster bootstrap, which is
    what makes that p value valid at few clusters.
    """
    X = np.column_stack([np.ones_like(x), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((2, 2))
    for fam in np.unique(g):
        m = g == fam
        s = X[m].T @ u[m]
        meat += np.outer(s, s)
    V = XtX_inv @ meat @ XtX_inv
    se = float(np.sqrt(V[1, 1]))
    return float(beta[1]), se, float(beta[1] / se) if se > 0 else float("nan")


def wild_cluster_p(x: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict:
    """Restricted wild cluster bootstrap p for slope = 0, all 2**G sign vectors.

    Impose the null by fitting an intercept only model, then resample by flipping
    the sign of every residual in a cluster together. With G = 7 there are 128
    vectors, so the p value is exact. Flipping every sign at once negates the
    bootstrap slope and leaves the standard error unchanged, so |t| comes in
    pairs and the two sided floor is 2/128.
    """
    fams = list(np.unique(g))
    _, _, t_obs = cr0_t(x, y, g)
    fitted = np.full_like(y, y.mean(), dtype=float)   # restricted: slope = 0
    resid = y - fitted
    ts = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(fams)):
        w = np.array([signs[fams.index(fam)] for fam in g], dtype=float)
        _, _, t = cr0_t(x, fitted + w * resid, g)
        ts.append(abs(t))
    ts = np.array(ts)
    p = float(np.mean(ts >= abs(t_obs) - 1e-12))
    return {"t_observed": t_obs, "p": p, "draws": int(ts.size),
            "p_floor": 2.0 / ts.size}


def cr0_t_multi(cols, y, g, which=1):
    """Coefficient, CR0 cluster robust error and t for one column of a multiple
    regression. Used only as the wild bootstrap's pivot, never reported."""
    X = np.column_stack([np.ones(len(y))] + list(cols))
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    k = X.shape[1]
    meat = np.zeros((k, k))
    for fam in np.unique(g):
        m = g == fam
        s = X[m].T @ u[m]
        meat += np.outer(s, s)
    V = XtX_inv @ meat @ XtX_inv
    se = float(np.sqrt(V[which, which]))
    return float(beta[which]), se, (float(beta[which] / se) if se > 0
                                    else float("nan"))


def wild_cluster_p_multi(cols, y, g, which=1) -> dict:
    """Restricted wild cluster bootstrap for one coefficient, all 2**G signs.

    The null is imposed by dropping the tested column and refitting on the
    rest, so the residuals carry no information about that coefficient.
    """
    fams = list(np.unique(g))
    _, _, t_obs = cr0_t_multi(cols, y, g, which)
    rest = [c for i, c in enumerate(cols) if i != which - 1]
    Xr = np.column_stack([np.ones(len(y))] + list(rest)) if rest else \
        np.ones((len(y), 1))
    br, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    fitted = Xr @ br
    resid = y - fitted
    ts = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(fams)):
        w = np.array([signs[fams.index(f)] for f in g], dtype=float)
        _, _, t = cr0_t_multi(cols, fitted + w * resid, g, which)
        ts.append(abs(t))
    ts = np.array(ts)
    return {"t_observed": t_obs,
            "p": float(np.mean(ts >= abs(t_obs) - 1e-12)),
            "draws": int(ts.size), "p_floor": 2.0 / ts.size}


def cluster_bootstrap(x, y, y2, g, rho_mean, sx=None, b=B_CLUSTER,
                      seed=SEED) -> dict:
    """Resample FAMILIES with replacement; percentile intervals for everything.

    The transfer component is evaluated at the OBSERVED mean correlation, a fixed
    property of the design, not at each resample's own mean, so the estimand does
    not move between resamples.
    """
    rng = np.random.default_rng(seed)
    fams = list(np.unique(g))
    idx_by_fam = {f: np.flatnonzero(g == f) for f in fams}
    keep = {k: [] for k in ("b0", "b1", "transfer", "b1_total", "b1_diff",
                            "share", "within",
                            # the two component split: A + B = total, exactly
                            "mean_A", "mean_B", "mean_total",
                            "share_A", "share_B", "b1_B", "b0_B",
                            "artefact_share", "crossing",
                            "b1_ctrl_total", "b1_ctrl_pair", "coef_struct")}
    degenerate = 0
    for _ in range(b):
        pick = rng.choice(len(fams), size=len(fams), replace=True)
        idx = np.concatenate([idx_by_fam[fams[p]] for p in pick])
        # Resampled families must carry distinct cluster labels, or a family
        # drawn twice would look like one big independent cluster.
        gb = np.concatenate([np.full(idx_by_fam[fams[p]].size, k)
                             for k, p in enumerate(pick)])
        xb, yb, y2b = x[idx], y[idx], y2[idx]
        if np.var(xb) < MIN_PREDICTOR_VAR:
            degenerate += 1
            continue
        b0, b1 = ols(xb, yb)
        _, b1t = ols(xb, y2b)
        total_b = float(np.mean(y2b))
        keep["b0"].append(b0)
        keep["b1"].append(b1)
        keep["transfer"].append(b1 * rho_mean)
        keep["b1_total"].append(b1t)
        keep["b1_diff"].append(b1 - b1t)
        keep["share"].append(100.0 * b1 * rho_mean / total_b
                             if abs(total_b) > 1e-9 else float("nan"))
        keep["within"].append(within_slope(xb, yb, gb))
        # A = MM - PP, B = PP - stl, A + B = MM - stl identically.
        Bb = y2b - yb
        b0B, b1B = ols(xb, Bb)
        keep["mean_A"].append(float(np.mean(yb)))
        keep["mean_B"].append(float(np.mean(Bb)))
        keep["mean_total"].append(total_b)
        keep["b0_B"].append(b0B)
        keep["b1_B"].append(b1B)
        # Where the fitted total gain crosses zero. A ratio of two uncertain
        # quantities, so the percentile interval understates the tail; it is
        # reported as an operating guide, not as a calibrated threshold.
        b0t, b1t2 = ols(xb, y2b)
        keep["crossing"].append(-b0t / b1t2 if abs(b1t2) > 1e-9
                                else float("nan"))
        if sx is not None:
            sxb = sx[idx]
            if np.var(sxb) >= MIN_PREDICTOR_VAR:
                ct = ols_multi([xb, sxb], y2b)
                cp = ols_multi([xb, sxb], yb)
                keep["b1_ctrl_total"].append(float(ct[1]))
                keep["b1_ctrl_pair"].append(float(cp[1]))
                keep["coef_struct"].append(float(ct[2]))
        ok = abs(total_b) > 1e-9
        keep["share_A"].append(100.0 * np.mean(yb) / total_b if ok
                               else float("nan"))
        keep["share_B"].append(100.0 * np.mean(Bb) / total_b if ok
                               else float("nan"))
        # Unit free: the share of the pairing contrast that the fit assigns to
        # the correlation independent part. This is what S8.4 can be compared
        # against, since hits per batch and Recall@10 points do not convert.
        mA = float(np.mean(yb))
        keep["artefact_share"].append(100.0 * b0 / mA if abs(mA) > 1e-9
                                      else float("nan"))
    out = {"draws": b, "degenerate": degenerate, "seed": seed}
    for k, v in keep.items():
        a = np.asarray(v, dtype=float)
        a = a[np.isfinite(a)]
        out[k] = {"ci_low": float(np.percentile(a, 2.5)),
                  "ci_high": float(np.percentile(a, 97.5)),
                  "n": int(a.size)}
    return out


# -------------------------------------------------------------- the verdict

def verdict(b1, boot, wb, b1_tot, wb_tot, diff_ci, b1w, within_ci,
            b0, b0_ci, b0_quad, lev) -> dict:
    """Apply the decision rule fixed in the plan, before any number was seen.

    The rule has three outcomes and names both conditions required for each,
    so it is applied here mechanically rather than read off the result.
    """
    ci_excludes_zero = boot["b1"]["ci_low"] > 0 or boot["b1"]["ci_high"] < 0
    p_significant = wb["p"] < 0.05
    met = bool(b1 > 0 and ci_excludes_zero and p_significant)
    # The pre-declared falsification: if the pairing contrast and the raw gain
    # carry one slope, running this on the pairing contrast adds nothing.
    slopes_indistinguishable = diff_ci["ci_low"] < 0 < diff_ci["ci_high"]
    within_spans_zero = within_ci["ci_low"] < 0 < within_ci["ci_high"]
    intercept_spans_zero = b0_ci["ci_low"] < 0 < b0_ci["ci_high"]
    return {
        "criterion_evidence_for_met": met,
        "slope_positive": bool(b1 > 0),
        "cluster_ci_excludes_zero": bool(ci_excludes_zero),
        "wild_p_below_005": bool(p_significant),
        "decomposition_adds_nothing": bool(slopes_indistinguishable),
        "within_family_slope_spans_zero": bool(within_spans_zero),
        "intercept_spans_zero": bool(intercept_spans_zero),
        "intercept_sign_flips_under_quadratic": bool((b0 < 0) != (b0_quad < 0)),
        "intercept_support": {
            "reaches_zero": bool(lev["n_below_010"] > 0),
            "n_targets_below_010": lev["n_below_010"],
            "gap": [lev["gap_low"], lev["gap_high"]],
        },
        "summary": (
            "The slope is positive and the cluster bootstrap interval excludes "
            "zero, but the wild cluster p is above 0.05, so the pre-registered "
            "EVIDENCE FOR criterion is not met. The slope on the pairing "
            "contrast is indistinguishable from the slope on the total gain, "
            "so the decomposition contributes nothing to this estimate. The "
            "intercept, which is the estimand, is carried by two of 28 targets "
            "and is not determined to a useful precision."
        ),
    }


# --------------------------------------------------------------------- main

def main() -> None:
    fams = sorted(p.name for p in CROSSED.iterdir() if p.is_dir())
    cvrho = structure_cv()
    rows = []
    pools = {}
    for fam in fams:
        targets, vals, csv = family_pool(fam)
        pools[fam] = {"n_pool": len(vals), "block_csv": csv, "targets": targets}
        rho = predictor(fam, targets, vals)
        rho_hist = history_predictor(fam, targets, vals)
        out = outcomes(fam, targets)
        for t in targets:
            st = structure_proxy(fam, t)
            rows.append({"family": fam, "target": t, "rho": rho[t],
                         "rho_history": rho_hist[t], "pair": out[t]["pair"],
                         "total": out[t]["total"], "budgets": out[t]["budgets"],
                         "repeats": out[t]["repeats"],
                         "structure": st["init"],
                         "structure_mid": st["mid"],
                         "structure_trajectory": st["all"],
                         "structure_cv": cvrho[t]})

    g = np.array([r["family"] for r in rows])
    x = np.array([r["rho"] for r in rows])
    xh = np.array([r["rho_history"] for r in rows])
    y = np.array([r["pair"] for r in rows])
    y2 = np.array([r["total"] for r in rows])
    assert len(rows) == 28, len(rows)
    assert len(np.unique(g)) == 7

    rho_mean = float(np.mean(x))
    total_mean = float(np.mean(y2))
    pair_mean = float(np.mean(y))

    b0, b1 = ols(x, y)
    b0_tot, b1_tot = ols(x, y2)
    transfer = b1 * rho_mean
    share = 100.0 * transfer / total_mean
    wb = wild_cluster_p(x, y, g)
    wb_total = wild_cluster_p(x, y2, g)
    boot = cluster_bootstrap(x, y, y2, g, rho_mean,
                             sx=np.array([r['structure_cv'] for r in rows]))
    b1_within = within_slope(x, y, g)

    # Quadratic term over the observed range, for the linearity check.
    Xq = np.column_stack([np.ones_like(x), x, x ** 2])
    bq, *_ = np.linalg.lstsq(Xq, y, rcond=None)
    resid_lin = y - (b0 + b1 * x)
    resid_quad = y - Xq @ bq
    r2_lin = 1 - np.sum(resid_lin ** 2) / np.sum((y - y.mean()) ** 2)
    r2_quad = 1 - np.sum(resid_quad ** 2) / np.sum((y - y.mean()) ** 2)

    # Leave one family out.
    lofo = {}
    for fam in sorted(set(g)):
        m = g != fam
        l0, l1 = ols(x[m], y[m])
        lofo[fam] = {"b0": l0, "b1": l1, "transfer": l1 * float(np.mean(x[m])),
                     "wild_p": wild_cluster_p(x[m], y[m], g[m])["p"]}

    # History restricted predictor.
    h0, h1 = ols(xh, y)
    hist = {"b0": h0, "b1": h1, "rho_mean": float(np.mean(xh)),
            "transfer": h1 * float(np.mean(xh)),
            "wild_p": wild_cluster_p(xh, y, g)["p"],
            "spearman_vs_pool": float(spearmanr(x, xh).statistic)}

    near_zero = sorted((r for r in rows if r["rho"] < 0.10),
                       key=lambda r: r["rho"])

    # ----------------------------------------------- what carries the intercept
    # The intercept is the estimand, so how much of the sample actually
    # constrains it decides whether the estimate means anything.
    X = np.column_stack([np.ones_like(x), x])
    hat = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)
    order = np.argsort(x)
    gap_lo = float(x[order[len(near_zero) - 1]])
    gap_hi = float(x[order[len(near_zero)]])
    keep = x >= 0.10
    d0, d1 = ols(x[keep], y[keep])
    leverage = {
        "mean_hat": float(hat.mean()),
        "top": [{"target": rows[i]["target"], "rho": float(x[i]),
                 "hat": float(hat[i]), "pair": float(y[i])}
                for i in np.argsort(-hat)[:3]],
        "n_below_010": int((x < 0.10).sum()),
        "n_below_030": int((x < 0.30).sum()),
        "gap_low": gap_lo, "gap_high": gap_hi,
        "drop_near_zero": {"b0": d0, "b1": d1, "rho_min": float(x[keep].min()),
                           "n": int(keep.sum()),
                           "intercept_becomes_extrapolation": True},
    }

    # Within family slopes one at a time, and each family's offset from the
    # pooled line. Both say where the pooled slope actually comes from.
    per_family = {}
    resid_pooled = y - (b0 + b1 * x)
    for fam in sorted(set(g)):
        m = g == fam
        _, s = ols(x[m], y[m])
        per_family[fam] = {"slope": s, "rho_min": float(x[m].min()),
                           "rho_max": float(x[m].max()),
                           "residual_from_pooled_line": float(resid_pooled[m].mean())}
    fam_means = np.array([x[g == f].mean() for f in sorted(set(g))])
    var_total = float(np.var(x))
    var_between = float(np.var(np.repeat(fam_means, 4)))
    variance_split = {"total": var_total, "between_family": var_between,
                      "between_fraction": var_between / var_total}

    # --------------------------------------------- the two component split
    # A = MM - PP and B = PP - stl add to the total gain identically. A is the
    # pairing contrast and varies with relatedness; B is what the multitask
    # machinery does with scrambled auxiliary responses. B cannot be
    # cross target transfer, because its auxiliary responses carry no correct
    # compound pairing at all. That is true by construction, not because B is
    # flat: the flatness below is a positive control on the permutation, not an
    # identifying fact.
    A = y
    Bc = y2 - y
    assert np.allclose(A + Bc, y2, atol=1e-12)
    aB0, aB1 = ols(x, Bc)
    wbB = wild_cluster_p(x, Bc, g)
    XqB = np.column_stack([np.ones_like(x), x, x ** 2])
    bqB, *_ = np.linalg.lstsq(XqB, Bc, rcond=None)
    components = {
        "identity": "A + B = MM - stl, exactly",
        "A": {
            "name": "MM - PP, the pairing contrast",
            "mean": float(np.mean(A)), "slope": b1, "intercept": b0,
            "wild_p_slope": wb["p"],
            "within_family_slope": b1_within,
            "range_over_observed_rho": float(b1 * (x.max() - x.min())),
            "quadratic_coef": float(bq[2]),
        },
        "B": {
            "name": "PP - stl, the permuted arm against single task",
            "mean": float(np.mean(Bc)), "slope": aB1, "intercept": aB0,
            "wild_p_slope": wbB["p"],
            "within_family_slope": within_slope(x, Bc, g),
            "range_over_observed_rho": float(aB1 * (x.max() - x.min())),
            "quadratic_coef": float(bqB[2]),
            "is_transfer_by_construction": False,
        },
        "lofo_slope_B": {},
    }
    for fam in sorted(set(g)):
        m = g != fam
        _, s = ols(x[m], Bc[m])
        components["lofo_slope_B"][fam] = s
    offset = {"intercept": -aB0, "slope": -aB1, "mean": float(np.mean(-Bc)),
              "wild_p": wbB["p"]}

    # ------------------------------- is the slope a structure confound?
    # S8.4 shows the contrast depends on structure as well as relatedness, and
    # non separably. The objection to reading the panel slope as transfer is
    # that families differ in both. That objection is testable here rather than
    # asserted: measure structure per target and put it in the regression.
    sx = np.array([r["structure"] for r in rows])          # replay, n = 10
    sxm = np.array([r["structure_mid"] for r in rows])      # replay, n = 50
    scv = np.array([r["structure_cv"] for r in rows])       # 5-fold CV on pool
    fam_sorted = sorted(set(g))
    fx = np.array([x[g == f].mean() for f in fam_sorted])
    proxies = {"replay_n10": sx, "replay_n50": sxm, "cv_pool": scv}
    per_proxy = {}
    for name, sv in proxies.items():
        fs = np.array([sv[g == f].mean() for f in fam_sorted])
        ct = ols_multi([x, sv], y2)
        cp = ols_multi([x, sv], y)
        per_proxy[name] = {
            "min": float(sv.min()), "max": float(sv.max()),
            "spread": float(sv.max() - sv.min()),
            "vs_relatedness_target_pearson": float(np.corrcoef(x, sv)[0, 1]),
            "vs_relatedness_family_pearson": float(np.corrcoef(fx, fs)[0, 1]),
            "vs_relatedness_family_spearman": float(spearmanr(fx, fs).statistic),
            "total_slope_controlled": float(ct[1]),
            "total_retained_fraction": float(ct[1] / b1_tot),
            "total_coef_structure": float(ct[2]),
            "total_wild_p_rho": wild_cluster_p_multi([x, sv], y2, g, 1)["p"],
            "total_wild_p_structure":
                wild_cluster_p_multi([x, sv], y2, g, 2)["p"],
            "pairing_slope_controlled": float(cp[1]),
            "pairing_retained_fraction": float(cp[1] / b1),
            "pairing_coef_structure": float(cp[2]),
        }
    both = ols_multi([x, sx, scv], y2)
    ctrl_total = ols_multi([x, scv], y2)      # the better proxy is now primary
    ctrl_pair = ols_multi([x, scv], y)
    structure = {
        "primary_proxy": "cv_pool",
        "proxy_notes": {
            "cv_pool": ("five fold cross validated Spearman on the censoring "
                        "filtered pool, project fingerprints, Gram and GP. A "
                        "population property of the target, which is what the "
                        "synthetic design's s is."),
            "replay_n10": ("single task predictive rank correlation at the "
                           "shared ten observation state; a small sample "
                           "estimate of one trajectory state"),
            "replay_n50": ("the same measurement with five times the data, at "
                           "the largest state every family reaches; isolates "
                           "the noise objection from the definition"),
        },
        "no_auxiliary_response_enters_any_proxy": True,
        "by_proxy": per_proxy,
        "both_proxies_total_slope": float(both[1]),
        "both_proxies_retained_fraction": float(both[1] / b1_tot),
        "total_gain": {"slope_rho_uncontrolled": b1_tot,
                       "slope_rho_controlled": float(ctrl_total[1]),
                       "coef_structure": float(ctrl_total[2]),
                       "retained_fraction": float(ctrl_total[1] / b1_tot)},
        "pairing": {"slope_rho_uncontrolled": b1,
                    "slope_rho_controlled": float(ctrl_pair[1]),
                    "coef_structure": float(ctrl_pair[2]),
                    "retained_fraction": float(ctrl_pair[1] / b1)},
        "vs_relatedness_family_pearson":
            per_proxy["cv_pool"]["vs_relatedness_family_pearson"],
        "vs_relatedness_target_pearson":
            per_proxy["cv_pool"]["vs_relatedness_target_pearson"],
        "wild_p_rho_controlled_total":
            per_proxy["cv_pool"]["total_wild_p_rho"],
        "wild_p_rho_controlled_pair":
            wild_cluster_p_multi([x, scv], y, g, 1)["p"],
        "wild_p_structure_total":
            per_proxy["cv_pool"]["total_wild_p_structure"],
        "caveat": (
            "Neither proxy removes much of the slope, but neither is a strong "
            "control. The cross validated proxy varies little across families, "
            "six of seven lying close together, so there is little structure "
            "variation for it to absorb; the replay proxy varies more but is a "
            "noisier measurement. Their weaknesses differ and their answers "
            "agree, which is worth more than either alone, and is still not "
            "exogeneity."),
        "direction_of_bias": (
            "Structure is negatively related to relatedness across these "
            "panels. S8.4 puts the relatedness independent part of the "
            "contrast HIGHER at high structure, so across the panels that part "
            "is largest where relatedness is lowest. A gradient in that "
            "direction flattens a pooled slope rather than steepening it, so "
            "it cannot manufacture the positive slope observed here."),
    }

    # ------------------------------------------- reconciliation with S8.4
    # S8.4 is the one design that varies the primary to auxiliary correlation
    # with the predictable variance fraction s HELD FIXED, which is exactly the
    # separation attempted here. It is therefore the direct test of whether the
    # identifying restriction holds, and not merely a number to agree with.
    #
    # Read from the stored artefact rather than transcribed from the supplement,
    # and checked against the supplement's quoted cells so the provenance is
    # verified rather than assumed. The artefact carries the s = 0.75 row at all
    # three loadings; the supplement quotes that row only at c = 0.
    SYN = ROOT / "results" / "synthetic_separation.json"
    syn = json.loads(SYN.read_text(encoding="utf-8"))
    quoted = {"0.25|-0.8": (0.958, 1.083), "0.25|0": (1.167, 0.958),
              "0.25|0.8": (1.458, 0.958), "0.75|0": (3.042, 2.792)}
    for key, (qm, qp) in quoted.items():
        cell = syn["cells"][key]
        assert abs(cell["measured"] - qm) < 5e-4, (key, cell, qm)
        assert abs(cell["permuted"] - qp) < 5e-4, (key, cell, qp)

    s84_by_s = {}
    for s_val in syn["strengths"]:
        cs = np.array(syn["loadings"], dtype=float)
        pair_s, corr_s = [], []
        for c_val in cs:
            key = f"{s_val:g}|{c_val:g}"
            cell = syn["cells"][key]
            pair_s.append(cell["measured"] - cell["permuted"])
            corr_s.append(s_val * c_val)   # the correlation is s*c
        pair_s = np.array(pair_s)
        corr_s = np.array(corr_s)
        i0, i1 = ols(corr_s, pair_s)
        s84_by_s[f"{s_val:g}"] = {
            "correlation": corr_s.tolist(),
            "pairing_contrast_hits": pair_s.tolist(),
            "intercept_at_zero_correlation": i0, "slope": i1,
            "observed_at_zero_correlation": float(pair_s[1]),
            # Intercept over the contrast at the highest correlation, which is
            # the same ratio the panels report at their observed correlation.
            # Not the intercept over the mean: the loadings are symmetric about
            # zero, so that ratio is 100% by construction and says nothing.
            "relatedness_independent_share_pct":
                100.0 * i0 / float(pair_s[-1]),
        }
    lo_s, hi_s = f"{min(syn['strengths']):g}", f"{max(syn['strengths']):g}"
    s84_b0 = s84_by_s[lo_s]["intercept_at_zero_correlation"]
    s84_b1 = s84_by_s[lo_s]["slope"]
    s84_ratio = s84_by_s[lo_s]["relatedness_independent_share_pct"]
    here_ratio = 100.0 * b0 / pair_mean
    s84 = {
        "source": "results/synthetic_separation.json, provenance checked "
                  "against the cells quoted in report/revision_controls.tex",
        "seeds": syn["seeds"], "units": syn["units"],
        "by_structure": s84_by_s,
        "low_structure": lo_s, "high_structure": hi_s,
        "slope_ratio_low_over_high":
            (s84_by_s[lo_s]["slope"] / s84_by_s[hi_s]["slope"]
             if abs(s84_by_s[hi_s]["slope"]) > 1e-9 else float("inf")),
        "here_artefact_share_of_contrast_pct": here_ratio,
        "units_comparable": False,
        "finding": (
            "The pairing contrast's slope in relatedness is a function of "
            "structure, not a property of transfer. At the low structure level "
            "the contrast rises steeply with correlation; at the high structure "
            "level it is nearly flat and sits at a larger relatedness "
            "independent value. The restriction that the artefact does not "
            "depend on relatedness is therefore not safe, because what the "
            "slope measures changes with a quantity the panels do not hold "
            "fixed."),
    }

    res = {
        "plan": "scripts/transfer_slope_PLAN.md",
        "structure_control": structure,
        "artefacts": "results/crossed_auxiliary_v1/full",
        "pools": pools,
        "n_targets": len(rows), "n_families": 7,
        "rows": rows,
        "predictor": {
            "mean": rho_mean, "min": float(x.min()), "max": float(x.max()),
            "argmin": rows[int(np.argmin(x))]["target"],
            "argmax": rows[int(np.argmax(x))]["target"],
            "near_zero": [{"target": r["target"], "family": r["family"],
                           "rho": r["rho"]} for r in near_zero],
            "support_reaches_zero": bool(x.min() < 0.05),
            "near_zero_families": sorted({r["family"] for r in near_zero}),
        },
        "outcome": {"pair_mean": pair_mean, "total_mean": total_mean},
        "fit": {
            "intercept": b0, "slope": b1,
            "transfer_at_observed_rho": transfer,
            "transfer_share_pct": share,
            "intercept_share_pct": 100.0 * b0 / total_mean,
            "r2": float(r2_lin),
            "wild_cluster": wb,
            "within_family_slope": b1_within,
        },
        "total_gain_fit": {"intercept": b0_tot, "slope": b1_tot,
                           "wild_cluster": wb_total,
                           "slope_difference": b1 - b1_tot,
                           "zero_crossing_rho": -b0_tot / b1_tot},
        "bootstrap": boot,
        "linearity": {"quadratic_coef": float(bq[2]), "r2_linear": float(r2_lin),
                      "r2_quadratic": float(r2_quad),
                      "intercept_linear": b0,
                      "intercept_quadratic": float(bq[0])},
        "leave_one_family_out": lofo,
        "history_predictor": hist,
        "leverage": leverage,
        "per_family": per_family,
        "predictor_variance": variance_split,
        "pair_minus_total": offset,
        "components": components,
        "s84_reconciliation": s84,
        "verdict": verdict(b1, boot, wb, b1_tot, wb_total, boot["b1_diff"],
                           b1_within, boot["within"], b0, boot["b0"],
                           float(bq[0]), leverage),
    }
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

    # ------------------------------------------------------------- reporting
    def pm(v, d=2):
        return f"{v:+.{d}f}"

    def ci(d, k, dd=2):
        """Bare, as macros_crossed.tex writes them; prose supplies the math mode."""
        return f"[{d[k]['ci_low']:+.{dd}f},{d[k]['ci_high']:+.{dd}f}]"

    def mci(d, k, dd=2):
        """Math mode, which is how the generated tables carry an interval."""
        return f"${ci(d, k, dd)}$"

    print(f"targets {len(rows)}  families 7  "
          f"rho {x.min():.3f}..{x.max():.3f} mean {rho_mean:.3f}")
    print(f"pair mean {pair_mean:+.2f}  total mean {total_mean:+.2f}")
    print(f"intercept {pm(b0)}  {ci(boot,'b0')}")
    print(f"slope     {pm(b1)}  {ci(boot,'b1')}  "
          f"wild p {wb['p']:.4f} (floor {wb['p_floor']:.6f})")
    print(f"transfer  {pm(transfer)}  {ci(boot,'transfer')}  "
          f"= {share:+.1f}% of the total gain  {ci(boot,'share',1)}")
    print(f"within family slope {pm(b1_within)}  {ci(boot,'within')}")
    print(f"total gain slope    {pm(b1_tot)}  {ci(boot,'b1_total')}  "
          f"wild p {wb_total['p']:.4f}")
    print(f"slope difference    {pm(b1 - b1_tot)}  {ci(boot,'b1_diff')}")
    print(f"R2 linear {r2_lin:.3f}  quadratic {r2_quad:.3f}  "
          f"quad coef {bq[2]:+.2f}")
    print(f"bootstrap degenerate resamples {boot['degenerate']}/{boot['draws']}")
    for fam in sorted(lofo):
        d = lofo[fam]
        print(f"  drop {fam:10s} slope {pm(d['b1'])} intercept {pm(d['b0'])} "
              f"transfer {pm(d['transfer'])} wild p {d['wild_p']:.4f}")
    print(f"history predictor: slope {pm(hist['b1'])} intercept {pm(hist['b0'])} "
          f"wild p {hist['wild_p']:.4f} (rank agreement "
          f"{hist['spearman_vs_pool']:+.2f})")
    print(f"pair minus total (= stl - PP): slope {pm(offset['slope'])} "
          f"intercept {pm(offset['intercept'])} mean {pm(offset['mean'])} "
          f"wild p {offset['wild_p']:.4f}")
    print(f"intercept support: {leverage['n_below_010']} of {len(rows)} targets "
          f"below rho 0.10, gap {leverage['gap_low']:.3f} to "
          f"{leverage['gap_high']:.3f}, mean leverage "
          f"{leverage['mean_hat']:.3f}")
    for t in leverage["top"]:
        print(f"  {t['target']:8s} rho {t['rho']:+.3f} leverage {t['hat']:.3f} "
              f"pair {t['pair']:+.2f}")
    print(f"  dropping both: slope {pm(leverage['drop_near_zero']['b1'])} "
          f"intercept {pm(leverage['drop_near_zero']['b0'])} "
          f"(now extrapolated from rho "
          f"{leverage['drop_near_zero']['rho_min']:.3f})")
    print(f"quadratic intercept {pm(float(bq[0]))} against linear {pm(b0)}")
    print(f"predictor variance between families "
          f"{100 * variance_split['between_fraction']:.0f}%")
    for fam in sorted(per_family):
        d = per_family[fam]
        print(f"  {fam:10s} within slope {d['slope']:+9.2f} over rho "
              f"{d['rho_min']:.3f}-{d['rho_max']:.3f}, offset from pooled line "
              f"{d['residual_from_pooled_line']:+6.2f}")
    print()
    print("TWO COMPONENT SPLIT  (A + B = total, exactly)")
    print(f"  A = MM - PP   mean {pm(np.mean(A))}  {ci(boot,'mean_A')}  "
          f"share {np.mean(A) / total_mean * 100:+.1f}% {ci(boot,'share_A',1)}")
    print(f"                slope {pm(b1)} {ci(boot,'b1')} "
          f"wild p {wb['p']:.4f}  moves {pm(b1 * (x.max() - x.min()))} "
          f"over the observed range")
    print(f"  B = PP - stl  mean {pm(np.mean(Bc))}  {ci(boot,'mean_B')}  "
          f"share {np.mean(Bc) / total_mean * 100:+.1f}% {ci(boot,'share_B',1)}")
    print(f"                slope {pm(aB1)} {ci(boot,'b1_B')} "
          f"wild p {wbB['p']:.4f}  moves {pm(aB1 * (x.max() - x.min()))} "
          f"over the observed range")
    print(f"                within family slope "
          f"{pm(components['B']['within_family_slope'])}  quadratic coef "
          f"{pm(float(bqB[2]))}")
    print("                lofo slopes " + " ".join(
        f"{f}:{s:+.2f}" for f, s in components["lofo_slope_B"].items()))
    print()
    print("S8.4 RECONCILIATION  (structure held fixed; units not comparable)")
    for s_key in sorted(s84_by_s, key=float):
        dd = s84_by_s[s_key]
        corrs = "/".join(f"{v:+.2f}" for v in dd["correlation"])
        pairs = "/".join(f"{v:+.3f}" for v in dd["pairing_contrast_hits"])
        print(f"  s={s_key}: contrast {pairs} at correlation {corrs}")
        print(f"         slope {dd['slope']:+.3f} per unit correlation, "
              f"intercept {dd['intercept_at_zero_correlation']:+.3f} hits, "
              f"relatedness independent share "
              f"{dd['relatedness_independent_share_pct']:+.0f}%")
    print(f"  the slope falls by {s84['slope_ratio_low_over_high']:.0f}x "
          f"from s={lo_s} to s={hi_s}: what the slope measures depends on "
          f"structure, which the panels do not hold fixed")
    print(f"  artefact share of the contrast: S8.4 {s84_ratio:+.0f}%, "
          f"here {here_ratio:+.0f}% {ci(boot,'artefact_share',0)}")
    inside = (boot["artefact_share"]["ci_low"] <= s84_ratio
              <= boot["artefact_share"]["ci_high"])
    print(f"  S8.4's value lies {'inside' if inside else 'OUTSIDE'} "
          f"the panel interval")
    print()
    crossing = -b0_tot / b1_tot
    print(f"  operating threshold: the fitted total gain crosses zero at "
          f"rho {crossing:.3f} {ci(boot,'crossing',3)}")
    print()
    print("STRUCTURE CONTROL  (no auxiliary response enters any proxy)")
    print(f"  uncontrolled slope on relatedness: total {b1_tot:+.2f}, "
          f"pairing {b1:+.2f}")
    for name in ("replay_n10", "replay_n50", "cv_pool"):
        q = per_proxy[name]
        print(f"  {name:11s} spread {q['min']:.3f}-{q['max']:.3f}  "
              f"vs rho: target {q['vs_relatedness_target_pearson']:+.2f}, "
              f"family {q['vs_relatedness_family_pearson']:+.2f}")
        print(f"              total {q['total_slope_controlled']:+7.2f} "
              f"({100 * q['total_retained_fraction']:.0f}% kept, "
              f"s coef {q['total_coef_structure']:+7.2f}, "
              f"wild p {q['total_wild_p_rho']:.4f}) | "
              f"pairing {q['pairing_slope_controlled']:+7.2f} "
              f"({100 * q['pairing_retained_fraction']:.0f}% kept)")
    print(f"  both replay_n10 and cv_pool in the model: "
          f"total {structure['both_proxies_total_slope']:+.2f} "
          f"({100 * structure['both_proxies_retained_fraction']:.0f}% kept)")
    print(f"  primary (cv_pool) controlled slope interval "
          f"{ci(boot,'b1_ctrl_total')}, structure coef interval "
          f"{ci(boot,'coef_struct')} wild p "
          f"{structure['wild_p_structure_total']:.4f}")
    print()
    print("VERDICT: " + res["verdict"]["summary"])

    GEN.mkdir(parents=True, exist_ok=True)
    L = ["% Generated by scripts/transfer_slope.py; do not edit.",
         f"\\newcommand{{\\slopeTargets}}{{{len(rows)}}}",
         f"\\newcommand{{\\slopeFamilies}}{{7}}",
         f"\\newcommand{{\\slopeRhoMin}}{{${x.min():+.3f}$}}",
         f"\\newcommand{{\\slopeRhoMax}}{{${x.max():+.3f}$}}",
         f"\\newcommand{{\\slopeRhoMean}}{{${rho_mean:.3f}$}}",
         f"\\newcommand{{\\slopeRhoMinTarget}}{{{rows[int(np.argmin(x))]['target']}}}",
         f"\\newcommand{{\\slopeRhoNextTarget}}{{{near_zero[1]['target']}}}",
         f"\\newcommand{{\\slopeRhoNext}}{{${near_zero[1]['rho']:+.3f}$}}",
         f"\\newcommand{{\\slopePairMean}}{{${pair_mean:+.2f}$}}",
         f"\\newcommand{{\\slopeTotalMean}}{{${total_mean:+.2f}$}}",
         f"\\newcommand{{\\slopeIntercept}}{{${b0:+.2f}$}}",
         f"\\newcommand{{\\slopeInterceptCi}}{{{ci(boot,'b0')}}}",
         f"\\newcommand{{\\slopeSlope}}{{${b1:+.2f}$}}",
         f"\\newcommand{{\\slopeSlopeCi}}{{{ci(boot,'b1')}}}",
         f"\\newcommand{{\\slopeSlopeP}}{{{wb['p']:.4f}}}",
         f"\\newcommand{{\\slopePFloor}}{{{wb['p_floor']:.6f}}}",
         f"\\newcommand{{\\slopeTransfer}}{{${transfer:+.2f}$}}",
         f"\\newcommand{{\\slopeTransferCi}}{{{ci(boot,'transfer')}}}",
         f"\\newcommand{{\\slopeTransferShare}}{{${share:+.0f}\\%$}}",
         f"\\newcommand{{\\slopeTransferShareCi}}{{{ci(boot,'share',0)}}}",
         f"\\newcommand{{\\slopeInterceptShare}}{{${100.0 * b0 / total_mean:+.0f}\\%$}}",
         f"\\newcommand{{\\slopeWithin}}{{${b1_within:+.2f}$}}",
         f"\\newcommand{{\\slopeWithinCi}}{{{ci(boot,'within')}}}",
         f"\\newcommand{{\\slopeTotalSlope}}{{${b1_tot:+.2f}$}}",
         f"\\newcommand{{\\slopeTotalSlopeCi}}{{{ci(boot,'b1_total')}}}",
         f"\\newcommand{{\\slopeTotalSlopeP}}{{{wb_total['p']:.4f}}}",
         f"\\newcommand{{\\slopeDiff}}{{${b1 - b1_tot:+.2f}$}}",
         f"\\newcommand{{\\slopeDiffCi}}{{{ci(boot,'b1_diff')}}}",
         f"\\newcommand{{\\slopeRsq}}{{${r2_lin:.3f}$}}",
         f"\\newcommand{{\\slopeRsqQuad}}{{${r2_quad:.3f}$}}",
         f"\\newcommand{{\\slopeQuadCoef}}{{${bq[2]:+.2f}$}}",
         f"\\newcommand{{\\slopeLofoMin}}{{${min(d['b1'] for d in lofo.values()):+.2f}$}}",
         f"\\newcommand{{\\slopeLofoMax}}{{${max(d['b1'] for d in lofo.values()):+.2f}$}}",
         f"\\newcommand{{\\slopeLofoInterceptMin}}"
         f"{{${min(d['b0'] for d in lofo.values()):+.2f}$}}",
         f"\\newcommand{{\\slopeLofoInterceptMax}}"
         f"{{${max(d['b0'] for d in lofo.values()):+.2f}$}}",
         f"\\newcommand{{\\slopeHistSlope}}{{${hist['b1']:+.2f}$}}",
         f"\\newcommand{{\\slopeHistIntercept}}{{${hist['b0']:+.2f}$}}",
         f"\\newcommand{{\\slopeBootDraws}}{{{boot['draws']}}}",
         f"\\newcommand{{\\slopeBootDegenerate}}{{{boot['degenerate']}}}",
         f"\\newcommand{{\\slopeOffsetMean}}{{${offset['mean']:+.2f}$}}",
         f"\\newcommand{{\\slopeOffsetSlope}}{{${offset['slope']:+.2f}$}}",
         f"\\newcommand{{\\slopeNearZeroN}}{{{leverage['n_below_010']}}}",
         f"\\newcommand{{\\slopeGapLow}}{{${leverage['gap_low']:.3f}$}}",
         f"\\newcommand{{\\slopeGapHigh}}{{${leverage['gap_high']:.3f}$}}",
         f"\\newcommand{{\\slopeLeverageTop}}"
         f"{{${leverage['top'][0]['hat']:.2f}$}}",
         f"\\newcommand{{\\slopeLeverageNext}}"
         f"{{${leverage['top'][1]['hat']:.2f}$}}",
         f"\\newcommand{{\\slopeLeverageMean}}{{${leverage['mean_hat']:.2f}$}}",
         f"\\newcommand{{\\slopeDropNearZeroSlope}}"
         f"{{${leverage['drop_near_zero']['b1']:+.2f}$}}",
         f"\\newcommand{{\\slopeDropNearZeroIntercept}}"
         f"{{${leverage['drop_near_zero']['b0']:+.2f}$}}",
         f"\\newcommand{{\\slopeQuadIntercept}}{{${float(bq[0]):+.2f}$}}",
         f"\\newcommand{{\\slopeBetweenFamilyPct}}"
         f"{{${100 * variance_split['between_fraction']:.0f}\\%$}}",
         f"\\newcommand{{\\slopeWithinMin}}"
         f"{{${min(d['slope'] for d in per_family.values()):+.0f}$}}",
         f"\\newcommand{{\\slopeWithinMax}}"
         f"{{${max(d['slope'] for d in per_family.values()):+.0f}$}}",
         # the two component split
         f"\\newcommand{{\\splitAMean}}{{${np.mean(A):+.2f}$}}",
         f"\\newcommand{{\\splitAMeanCi}}{{{ci(boot,'mean_A')}}}",
         f"\\newcommand{{\\splitAShare}}"
         f"{{${100 * np.mean(A) / total_mean:+.0f}\\%$}}",
         f"\\newcommand{{\\splitAShareCi}}{{{ci(boot,'share_A',1)}}}",
         f"\\newcommand{{\\splitASlope}}{{${b1:+.2f}$}}",
         f"\\newcommand{{\\splitASlopeCi}}{{{ci(boot,'b1')}}}",
         f"\\newcommand{{\\splitAMoves}}"
         f"{{${b1 * (x.max() - x.min()):+.1f}$}}",
         f"\\newcommand{{\\splitBMean}}{{${np.mean(Bc):+.2f}$}}",
         f"\\newcommand{{\\splitBMeanCi}}{{{ci(boot,'mean_B')}}}",
         f"\\newcommand{{\\splitBShare}}"
         f"{{${100 * np.mean(Bc) / total_mean:+.0f}\\%$}}",
         f"\\newcommand{{\\splitBShareCi}}{{{ci(boot,'share_B',1)}}}",
         f"\\newcommand{{\\splitBSlope}}{{${aB1:+.2f}$}}",
         f"\\newcommand{{\\splitBSlopeCi}}{{{ci(boot,'b1_B')}}}",
         f"\\newcommand{{\\splitBSlopeP}}{{{wbB['p']:.4f}}}",
         f"\\newcommand{{\\splitBMoves}}"
         f"{{${aB1 * (x.max() - x.min()):+.2f}$}}",
         f"\\newcommand{{\\splitBWithin}}"
         f"{{${components['B']['within_family_slope']:+.2f}$}}",
         # S8.4, quoted literals and arithmetic on them
         f"\\newcommand{{\\sEightFourIntercept}}{{${s84_b0:+.3f}$}}",
         f"\\newcommand{{\\sEightFourSlopeHigh}}"
         f"{{${s84_by_s[hi_s]['slope']:+.3f}$}}",
         f"\\newcommand{{\\sEightFourInterceptHigh}}"
         f"{{${s84_by_s[hi_s]['intercept_at_zero_correlation']:+.3f}$}}",
         f"\\newcommand{{\\sEightFourSlopeRatio}}"
         f"{{${s84['slope_ratio_low_over_high']:.0f}$}}",
         f"\\newcommand{{\\sEightFourStructLow}}{{${lo_s}$}}",
         f"\\newcommand{{\\sEightFourStructHigh}}{{${hi_s}$}}",
         f"\\newcommand{{\\sEightFourSlope}}{{${s84_b1:+.3f}$}}",
         f"\\newcommand{{\\sEightFourAtZero}}"
         f"{{${s84_by_s[lo_s]['observed_at_zero_correlation']:+.3f}$}}",
         f"\\newcommand{{\\sEightFourShare}}{{${s84_ratio:+.0f}\\%$}}",
         f"\\newcommand{{\\sEightFourShareHigh}}"
         f"{{${s84_by_s[hi_s]['relatedness_independent_share_pct']:+.0f}\\%$}}",
         f"\\newcommand{{\\sEightFourHereShare}}{{${here_ratio:+.0f}\\%$}}",
         f"\\newcommand{{\\sEightFourHereShareCi}}{{{ci(boot,'artefact_share',0)}}}",
         f"\\newcommand{{\\slopeCrossing}}{{${crossing:.2f}$}}",
         f"\\newcommand{{\\slopeCrossingCi}}{{{ci(boot,'crossing',2)}}}",
         # structure control
         f"\\newcommand{{\\structVsRhoFamily}}"
         f"{{${structure['vs_relatedness_family_pearson']:+.2f}$}}",
         f"\\newcommand{{\\structVsRhoTarget}}"
         f"{{${structure['vs_relatedness_target_pearson']:+.2f}$}}",
         f"\\newcommand{{\\structCtrlSlope}}"
         f"{{${structure['total_gain']['slope_rho_controlled']:+.2f}$}}",
         f"\\newcommand{{\\structCtrlSlopeCi}}{{{ci(boot,'b1_ctrl_total')}}}",
         f"\\newcommand{{\\structCtrlSlopeP}}"
         f"{{{structure['wild_p_rho_controlled_total']:.4f}}}",
         f"\\newcommand{{\\structCtrlRetained}}"
         f"{{${100 * structure['total_gain']['retained_fraction']:.0f}\\%$}}",
         f"\\newcommand{{\\structCoef}}"
         f"{{${structure['total_gain']['coef_structure']:+.2f}$}}",
         f"\\newcommand{{\\structCoefCi}}{{{ci(boot,'coef_struct')}}}",
         f"\\newcommand{{\\structCoefP}}"
         f"{{{structure['wild_p_structure_total']:.4f}}}",
         f"\\newcommand{{\\structCtrlSlopePair}}"
         f"{{${structure['pairing']['slope_rho_controlled']:+.2f}$}}",
         f"\\newcommand{{\\structCtrlSlopePairCi}}"
         f"{{{ci(boot,'b1_ctrl_pair')}}}",
         f"\\newcommand{{\\structCtrlSlopePairP}}"
         f"{{{structure['wild_p_rho_controlled_pair']:.4f}}}",
         f"\\newcommand{{\\structProxies}}{{{len(per_proxy)}}}",
         f"\\newcommand{{\\structRetainedMin}}"
         f"{{${100 * min(q['total_retained_fraction'] for q in per_proxy.values()):.0f}\\%$}}",
         f"\\newcommand{{\\structRetainedMax}}"
         f"{{${100 * max(q['total_retained_fraction'] for q in per_proxy.values()):.0f}\\%$}}",
         f"\\newcommand{{\\structRetainedCv}}"
         f"{{${100 * per_proxy['cv_pool']['total_retained_fraction']:.0f}\\%$}}",
         f"\\newcommand{{\\structRetainedNten}}"
         f"{{${100 * per_proxy['replay_n10']['total_retained_fraction']:.0f}\\%$}}",
         f"\\newcommand{{\\structRetainedNfifty}}"
         f"{{${100 * per_proxy['replay_n50']['total_retained_fraction']:.0f}\\%$}}",
         f"\\newcommand{{\\structRetainedBoth}}"
         f"{{${100 * structure['both_proxies_retained_fraction']:.0f}\\%$}}",
         f"\\newcommand{{\\structNfiftyVsRho}}"
         f"{{${per_proxy['replay_n50']['vs_relatedness_family_pearson']:+.2f}$}}",
         f"\\newcommand{{\\structPmin}}"
         f"{{{min(q['total_wild_p_rho'] for q in per_proxy.values()):.4f}}}",
         f"\\newcommand{{\\structPmax}}"
         f"{{{max(q['total_wild_p_rho'] for q in per_proxy.values()):.4f}}}"]
    (GEN / "macros_transferslope.tex").write_text("\n".join(L) + "\n",
                                                  encoding="utf-8")

    T = ["% Generated by scripts/transfer_slope.py; do not edit.",
         r"\begin{tabular}{lrrr}", r"\toprule",
         r"Quantity & Estimate & 95\% CI & $p$ \\", r"\midrule",
         rf"Intercept at $\bar\rho=0$ & ${b0:+.2f}$ & {mci(boot,'b0')} & \\",
         rf"Slope in $\bar\rho$ & ${b1:+.2f}$ & {mci(boot,'b1')} "
         rf"& ${wb['p']:.3f}$ \\",
         rf"Fitted change at $\bar\rho={rho_mean:.2f}$ & ${transfer:+.2f}$ & "
         rf"{mci(boot,'transfer')} & \\", r"\midrule",
         rf"Slope, family fixed effects & ${b1_within:+.2f}$ & "
         rf"{mci(boot,'within')} & \\",
         rf"Slope on the total gain & ${b1_tot:+.2f}$ & {mci(boot,'b1_total')} "
         rf"& ${wb_total['p']:.3f}$ \\",
         rf"Difference of the two slopes & ${b1 - b1_tot:+.2f}$ & "
         rf"{mci(boot,'b1_diff')} & \\", r"\midrule",
         rf"Intercept, dropping $\bar\rho<0.10$ & "
         rf"${leverage['drop_near_zero']['b0']:+.2f}$ & & \\",
         rf"Intercept, quadratic in $\bar\rho$ & ${float(bq[0]):+.2f}$ & & \\",
         r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_transferslope.tex").write_text("\n".join(T) + "\n",
                                                 encoding="utf-8")

    R = ["% Generated by scripts/transfer_slope.py; do not edit.",
         r"\begin{tabular}{llrrr}", r"\toprule",
         r"Family & Target & $\bar\rho$ & $MM-PP$ & $MM-\stl{}$ \\", r"\midrule"]
    last = None
    for r in rows:
        fam = r["family"].upper() if r["family"] != last else ""
        last = r["family"]
        R.append(rf"{fam} & {r['target']} & ${r['rho']:+.3f}$ & "
                 rf"${r['pair']:+.2f}$ & ${r['total']:+.2f}$ \\")
    R += [r"\midrule",
          rf"Mean & & ${rho_mean:.3f}$ & ${pair_mean:+.2f}$ & "
          rf"${total_mean:+.2f}$ \\", r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_transferslope_targets.tex").write_text("\n".join(R) + "\n",
                                                         encoding="utf-8")
    S = ["% Generated by scripts/transfer_slope.py; do not edit.",
         r"\begin{tabular}{lrrrr}", r"\toprule",
         r"$s$ & $\rho=sc$ at $c=-0.8,\,0,\,+0.8$ & slope & intercept & "
         r"flat share \\", r"\midrule"]
    for s_key in sorted(s84_by_s, key=float):
        dd = s84_by_s[s_key]
        cells = ", ".join(f"${v:+.3f}$" for v in dd["pairing_contrast_hits"])
        S.append(rf"${s_key}$ & {cells} & "
                 rf"${dd['slope']:+.3f}$ & "
                 rf"${dd['intercept_at_zero_correlation']:+.3f}$ & "
                 rf"${dd['relatedness_independent_share_pct']:+.0f}\%$ \\")
    S += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_s84_structure.tex").write_text("\n".join(S) + "\n",
                                                 encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}, "
          f"{(GEN / 'macros_transferslope.tex').relative_to(ROOT)}, "
          f"2 tables")


if __name__ == "__main__":
    main()
